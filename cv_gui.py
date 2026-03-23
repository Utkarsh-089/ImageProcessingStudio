import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk, ImageDraw, ImageOps
import cv2
import numpy as np
import os
import threading
from functools import partial

try:
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas as pdfcanvas
    from reportlab.lib.utils import ImageReader
    REPORTLAB_AVAILABLE = True
except Exception:
    REPORTLAB_AVAILABLE = False

SAMPLE_PATH = "/mnt/data/d47eb1fd-7cd5-469d-9caf-dc288cae8df9.png"

def to_grayscale(img_cv):
    if img_cv is None:
        return None
    if len(img_cv.shape) == 2:
        return img_cv.copy()
    return cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY)

def smooth_image(img_cv, method='none', ksize=5, sigma=1.0):
    if method == 'gaussian':
        return cv2.GaussianBlur(img_cv, (ksize, ksize), sigma)
    if method == 'median':
        return cv2.medianBlur(img_cv, ksize)
    if method == 'bilateral':
        return cv2.bilateralFilter(img_cv, ksize, int(sigma*25), int(sigma*25))
    return img_cv

def canny_edges(img_cv, t1=50, t2=150):
    if img_cv is None:
        return None
    gray = to_grayscale(img_cv)
    blurred = cv2.GaussianBlur(gray, (5,5), 1.0)
    edges = cv2.Canny(blurred, t1, t2)
    return cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)

def deskew_image(img_cv):
    gray = to_grayscale(img_cv)
    if gray is None:
        return img_cv
    thresh = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY, 15, 11)
    thresh_inv = 255 - thresh
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    closed = cv2.morphologyEx(thresh_inv, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return img_cv
    largest = max(contours, key=cv2.contourArea)
    rect = cv2.minAreaRect(largest)
    angle = rect[-1]
    if angle < -45:
        angle = -(90 + angle)
    else:
        angle = -angle
    (h, w) = img_cv.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    deskewed = cv2.warpAffine(img_cv, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return deskewed

def compress_cv2_to_jpeg(img, out_path, quality=90):
    params = [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)]
    ext = os.path.splitext(out_path)[1]
    if not ext:
        out_path += '.jpg'
    _, enc = cv2.imencode('.jpg', img, params)
    enc.tofile(out_path)

def compute_psnr(a, b):
    if a is None or b is None:
        return None
    a = a.astype(np.float32)
    b = b.astype(np.float32)
    mse = np.mean((a - b) ** 2)
    if mse == 0:
        return float('inf')
    PIXEL_MAX = 255.0
    return 20 * np.log10(PIXEL_MAX / np.sqrt(mse))

def apply_clahe(img_cv, clip=2.0, tiles=(8,8)):
    if img_cv is None:
        return None
    if len(img_cv.shape) == 2:
        clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=tiles)
        return clahe.apply(img_cv)
    lab = cv2.cvtColor(img_cv, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=tiles)
    l2 = clahe.apply(l)
    lab2 = cv2.merge((l2, a, b))
    return cv2.cvtColor(lab2, cv2.COLOR_LAB2BGR)

class Debouncer:
    def __init__(self, delay_s, fn):
        self.delay = delay_s
        self.fn = fn
        self.timer = None

    def call(self, *a, **kw):
        if self.timer:
            self.timer.cancel()
        self.timer = threading.Timer(self.delay, self.fn, args=a, kwargs=kw)
        self.timer.start()

# ---------------- GUI ----------------

class CVApp:
    def __init__(self, root):
        self.root = root
        root.title('Image Processing — Patched GUI (scrollable)')
        self.root.minsize(1100, 720)

        # create outer canvas + vertical scrollbar to host entire UI
        self.outer_canvas = tk.Canvas(root, borderwidth=0, highlightthickness=0)
        self.v_scroll = ttk.Scrollbar(root, orient='vertical', command=self.outer_canvas.yview)
        self.outer_canvas.configure(yscrollcommand=self.v_scroll.set)

        self.v_scroll.pack(side='right', fill='y')
        self.outer_canvas.pack(side='left', fill='both', expand=True)

        # frame inside canvas that will contain entire UI
        self.container = ttk.Frame(self.outer_canvas)
        self.container_id = self.outer_canvas.create_window((0,0), window=self.container, anchor='nw')

        # bind configure to update scrolling region
        self.container.bind('<Configure>', self._on_frame_configure)
        self.outer_canvas.bind('<Configure>', self._on_canvas_configure)

        # handle mousewheel for scrolling (Windows and *nix)
        self.outer_canvas.bind_all('<MouseWheel>', self._on_mousewheel)        # Windows
        self.outer_canvas.bind_all('<Button-4>', self._on_mousewheel)        # Linux scroll up
        self.outer_canvas.bind_all('<Button-5>', self._on_mousewheel)        # Linux scroll down

        # build UI inside container frame (same layout as before)
        self._build_style()
        self._build_layout(self.container)

        # image variables
        self.img_cv = None
        self.orig_cv = None
        self.processed_cv = None
        self.current_zoom = 1.0
        self.debouncer = Debouncer(0.16, self._apply_and_show)
        self.force_canny = False

        # auto-load sample if present
        if os.path.exists(SAMPLE_PATH):
            self.load_image(SAMPLE_PATH)

    def _on_frame_configure(self, event):
        # Update scrollregion to fit inner frame
        self.outer_canvas.configure(scrollregion=self.outer_canvas.bbox("all"))

    def _on_canvas_configure(self, event):
        # Make the inner frame width match the canvas width
        canvas_width = event.width
        self.outer_canvas.itemconfig(self.container_id, width=canvas_width)

    def _on_mousewheel(self, event):
        # cross-platform mouse wheel support
        if event.num == 4:  # Linux scroll up
            delta = -1
        elif event.num == 5:  # Linux scroll down
            delta = 1
        else:
            delta = -1 * (event.delta // 120)
        self.outer_canvas.yview_scroll(delta, "units")

    def _build_style(self):
        style = ttk.Style(self.root)
        try:
            style.theme_use('clam')
        except Exception:
            pass
        self.root.configure(bg='#22303f')
        style.configure('Card.TFrame', background='#f7f8fa', relief='flat')
        style.configure('Header.TLabel', font=('Segoe UI', 14, 'bold'), background='#22303f', foreground='white')
        style.configure('TButton', padding=6)
        style.configure('TLabel', padding=3)

    def _build_layout(self, parent):
        # header
        header = ttk.Frame(parent)
        header.grid(row=0, column=0, columnspan=3, sticky='ew', pady=(8,8))
        ttk.Label(header, text='Image Processing Studio', style='Header.TLabel').pack(side='left', padx=12)

        # left controls (card)
        left_card = ttk.Frame(parent, style='Card.TFrame', padding=(10,10))
        left_card.grid(row=1, column=0, sticky='nsw', padx=(12,6), pady=(6,12))

        ttk.Button(left_card, text='Load Image', command=self.on_load).grid(row=0, column=0, sticky='ew')
        ttk.Button(left_card, text='Load Folder (Batch)', command=self.on_load_folder).grid(row=1, column=0, sticky='ew', pady=(6,0))
        ttk.Button(left_card, text='Save Result', command=self.on_save).grid(row=2, column=0, sticky='ew', pady=(6,6))
        ttk.Button(left_card, text='Reset Image', command=self.reset_image).grid(row=3, column=0, sticky='ew', pady=(0,6))
        ttk.Button(left_card, text='Reset All (image + controls)', command=self.reset_all).grid(row=4, column=0, sticky='ew', pady=(0,6))
        ttk.Button(left_card, text='Export PDF Report', command=self.on_export_pdf).grid(row=5, column=0, sticky='ew')

        ttk.Label(left_card, text='Presets').grid(row=6, column=0, sticky='w', pady=(8,0))
        pframe = ttk.Frame(left_card)
        pframe.grid(row=7, column=0, sticky='ew', pady=(4,8))
        ttk.Button(pframe, text='Document Enhance', command=partial(self.apply_preset, 'doc')).grid(row=0,column=0,sticky='ew')
        ttk.Button(pframe, text='Photo Enhance', command=partial(self.apply_preset, 'photo')).grid(row=0,column=1,sticky='ew',padx=(6,0))
        ttk.Button(pframe, text='Edges', command=partial(self.apply_preset, 'edges')).grid(row=1,column=0,sticky='ew',pady=(6,0))

        ttk.Separator(left_card).grid(row=8, column=0, sticky='ew', pady=(6,6))
        ttk.Label(left_card, text='Options').grid(row=9, column=0, sticky='w')

        self.var_deskew = tk.BooleanVar(value=False)
        ttk.Checkbutton(left_card, text='Auto Deskew', variable=self.var_deskew, command=self.on_option_change).grid(row=10, column=0, sticky='w')

        self.var_gray = tk.BooleanVar(value=False)
        ttk.Checkbutton(left_card, text='Grayscale', variable=self.var_gray, command=self.on_option_change).grid(row=11, column=0, sticky='w')

        ttk.Label(left_card, text='Smoothing').grid(row=12, column=0, sticky='w', pady=(6,0))
        self.smooth_combo = ttk.Combobox(left_card, values=['none','gaussian','median','bilateral'], state='readonly')
        self.smooth_combo.set('none')
        self.smooth_combo.grid(row=13, column=0, sticky='ew')
        self.smooth_combo.bind('<<ComboboxSelected>>', lambda e: self.on_option_change())

        ttk.Label(left_card, text='Kernel (odd)').grid(row=14, column=0, sticky='w')
        self.k_var = tk.IntVar(value=5)
        kspin = ttk.Spinbox(left_card, from_=1, to=49, increment=2, textvariable=self.k_var, width=6, command=self.on_option_change)
        kspin.grid(row=15, column=0, sticky='w')

        ttk.Label(left_card, text='Sigma').grid(row=16, column=0, sticky='w')
        self.sigma_var = tk.DoubleVar(value=1.0)
        sscale = ttk.Scale(left_card, from_=0.1, to=10.0, variable=self.sigma_var, command=lambda e: self.on_option_change())
        sscale.grid(row=17, column=0, sticky='ew')

        ttk.Label(left_card, text='Canny t1 / t2').grid(row=18, column=0, sticky='w', pady=(6,0))
        cframe = ttk.Frame(left_card)
        cframe.grid(row=19, column=0, sticky='ew')
        self.t1_var = tk.IntVar(value=50)
        self.t2_var = tk.IntVar(value=150)
        ttk.Scale(cframe, from_=1, to=300, variable=self.t1_var, command=lambda e: self.on_option_change()).grid(row=0,column=0,sticky='ew')
        ttk.Scale(cframe, from_=1, to=300, variable=self.t2_var, command=lambda e: self.on_option_change()).grid(row=1,column=0,sticky='ew')

        ttk.Separator(left_card).grid(row=20, column=0, sticky='ew', pady=(6,6))
        ttk.Label(left_card, text='Contrast & Brightness').grid(row=21, column=0, sticky='w')
        self.contrast_var = tk.DoubleVar(value=1.0)
        ttk.Scale(left_card, from_=0.2, to=3.0, variable=self.contrast_var, command=lambda e: self.on_option_change()).grid(row=22, column=0, sticky='ew')
        self.brightness_var = tk.IntVar(value=0)
        ttk.Scale(left_card, from_=-100, to=100, variable=self.brightness_var, command=lambda e: self.on_option_change()).grid(row=23, column=0, sticky='ew')

        ttk.Separator(left_card).grid(row=24, column=0, sticky='ew', pady=(6,6))
        self.var_clahe = tk.BooleanVar(value=False)
        ttk.Checkbutton(left_card, text='Apply CLAHE (Realtime)', variable=self.var_clahe, command=self.on_option_change).grid(row=25, column=0, sticky='w')
        ttk.Label(left_card, text='CLAHE clip').grid(row=26, column=0, sticky='w')
        self.clahe_clip = tk.DoubleVar(value=2.0)
        ttk.Scale(left_card, from_=1.0, to=5.0, variable=self.clahe_clip, command=lambda e: self.on_option_change()).grid(row=27, column=0, sticky='ew')
        ttk.Label(left_card, text='CLAHE tilesize').grid(row=28, column=0, sticky='w')
        self.clahe_tiles = tk.IntVar(value=8)
        ttk.Spinbox(left_card, from_=4, to=64, increment=2, textvariable=self.clahe_tiles, width=6, command=self.on_option_change).grid(row=29, column=0, sticky='w')

        ttk.Separator(left_card).grid(row=30, column=0, sticky='ew', pady=(6,6))
        ttk.Label(left_card, text='JPEG save quality').grid(row=31, column=0, sticky='w')
        self.quality_var = tk.IntVar(value=90)
        ttk.Scale(left_card, from_=10, to=100, variable=self.quality_var, orient='horizontal').grid(row=32, column=0, sticky='ew')

        ttk.Button(left_card, text='Apply (preview)', command=self._apply_and_show).grid(row=33, column=0, sticky='ew', pady=(8,0))

        # Right: preview + histogram
        right_card = ttk.Frame(parent, padding=(8,8))
        right_card.grid(row=1, column=1, columnspan=2, sticky='nsew', padx=(6,12), pady=(6,12))
        parent.columnconfigure(1, weight=1)
        parent.rowconfigure(1, weight=1)

        tb = ttk.Frame(right_card)
        tb.pack(fill='x')
        ttk.Button(tb, text='Zoom +', command=lambda: self.zoom(1.25)).pack(side='left')
        ttk.Button(tb, text='Zoom -', command=lambda: self.zoom(0.8)).pack(side='left')
        ttk.Button(tb, text='Reset Zoom', command=lambda: self.set_zoom(1.0)).pack(side='left')
        ttk.Button(tb, text='Auto-Contrast', command=self.auto_contrast).pack(side='left', padx=(6,0))

        panes = ttk.PanedWindow(right_card, orient='horizontal')
        panes.pack(fill='both', expand=True, pady=(8,6))

        canv_w, canv_h = 520, 620
        orig_frame = ttk.Frame(panes)
        proc_frame = ttk.Frame(panes)
        panes.add(orig_frame)
        panes.add(proc_frame)

        # labels for clarity
        ttk.Label(orig_frame, text='Original Image').pack(anchor='center', pady=(6,0))
        self.orig_canvas = tk.Canvas(orig_frame, bg='#222', width=canv_w, height=canv_h, bd=0, highlightthickness=0)
        self.orig_canvas.pack(fill='both', expand=True, padx=6, pady=(6,12))

        ttk.Label(proc_frame, text='Processed / Final Image').pack(anchor='center', pady=(6,0))
        self.proc_canvas = tk.Canvas(proc_frame, bg='#111', width=canv_w, height=canv_h, bd=0, highlightthickness=0)
        self.proc_canvas.pack(fill='both', expand=True, padx=6, pady=(6,12))

        # Histogram (RGB) — Scrollable inside the full-scroll UI
        hist_frame = ttk.Frame(parent)
        hist_frame.grid(row=2, column=0, columnspan=3, sticky='ew', padx=(12,12), pady=(6,12))
        ttk.Label(hist_frame, text='Color Histogram (RGB)').pack(anchor='w')
        hist_container = ttk.Frame(hist_frame)
        hist_container.pack(fill='both', expand=True)
        scroll_y = ttk.Scrollbar(hist_container, orient='vertical')
        scroll_y.pack(side='right', fill='y')
        self.hist_canvas = tk.Canvas(hist_container, width=800, height=400, bg='white', yscrollcommand=scroll_y.set)
        self.hist_canvas.pack(side='left', fill='both', expand=True)
        scroll_y.config(command=self.hist_canvas.yview)
        self.hist_canvas.config(scrollregion=(0, 0, 800, 400))

        # status / progress
        status = ttk.Frame(parent)
        status.grid(row=3, column=0, columnspan=3, sticky='ew')
        self.status_label = ttk.Label(status, text='Ready')
        self.status_label.pack(side='left', padx=(12,0))
        self.progress = ttk.Progressbar(status, mode='determinate')
        self.progress.pack(side='right', fill='x', expand=True, padx=(6,12))

    # ---------------- Loading / Saving / Batch ----------------

    def on_load(self):
        fn = filedialog.askopenfilename(filetypes=[('Images','*.png;*.jpg;*.jpeg;*.bmp;*.tif;*.tiff')])
        if not fn:
            return
        self.load_image(fn)

    def on_load_folder(self):
        folder = filedialog.askdirectory()
        if not folder:
            return
        self.batch_folder = folder
        messagebox.showinfo('Batch folder chosen', f'Will process images in:\\n{folder}\\nClick \"Save Result\" to run batch.')

    def on_save(self):
        # batch?
        if hasattr(self, 'batch_folder') and self.batch_folder and messagebox.askyesno('Run batch', 'Save in batch mode? This will process all images in the selected folder.'):
            outdir = filedialog.askdirectory(title='Select output folder for batch results')
            if not outdir:
                return
            threading.Thread(target=self._run_batch, args=(self.batch_folder, outdir), daemon=True).start()
            return

        if self.processed_cv is None:
            messagebox.showwarning('No result', 'Apply filters first (click Apply).')
            return
        fn = filedialog.asksaveasfilename(defaultextension='.jpg', filetypes=[('JPEG','*.jpg;*.jpeg'),('PNG','*.png')])
        if not fn:
            return
        try:
            if fn.lower().endswith(('.jpg', '.jpeg')):
                compress_cv2_to_jpeg(self.processed_cv, fn, quality=self.quality_var.get())
            else:
                rgb = cv2.cvtColor(self.processed_cv, cv2.COLOR_BGR2RGB)
                Image.fromarray(rgb).save(fn)
            # auto side-by-side export
            base, ext = os.path.splitext(fn)
            side_fn = f"{base}_side_by_side{ext or '.jpg'}"
            self._export_side_by_side(self.img_cv, self.processed_cv, side_fn)
            messagebox.showinfo('Saved', f'Saved to:\\n{fn}\\nSide-by-side exported to:\\n{side_fn}')
        except Exception as e:
            messagebox.showerror('Save error', str(e))

    def _run_batch(self, infolder, outfolder):
        files = [os.path.join(infolder, f) for f in os.listdir(infolder) if f.lower().endswith(('.png','.jpg','.jpeg','.tif','.bmp'))]
        n = len(files)
        if n == 0:
            messagebox.showwarning('No images', 'No images found in folder')
            return
        self._set_status(f'Batch: {n} files')
        self.progress['maximum'] = n
        self.progress['value'] = 0
        for i, f in enumerate(files, start=1):
            try:
                arr = cv2.imdecode(np.fromfile(f, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
                if arr is None: continue
                if arr.ndim == 2:
                    arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
                if arr.shape[2] == 4:
                    arr = cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
                self.img_cv = arr
                self.orig_cv = arr.copy()
                self._apply_processing()
                base = os.path.splitext(os.path.basename(f))[0]
                outp = os.path.join(outfolder, f'{base}_proc.jpg')
                compress_cv2_to_jpeg(self.processed_cv, outp, quality=self.quality_var.get())
                sidep = os.path.join(outfolder, f'{base}_side_by_side.jpg')
                self._export_side_by_side(self.img_cv, self.processed_cv, sidep)
                if REPORTLAB_AVAILABLE:
                    pdfp = os.path.join(outfolder, f'{base}_report.pdf')
                    self._create_pdf_report(sidep, pdfp)
            except Exception as e:
                print('Batch file failed', f, e)
            self.progress['value'] = i
        self._set_status('Batch finished')
        messagebox.showinfo('Batch finished', f'Processed {n} files. Saved in:\\n{outfolder}')
        self.progress['value'] = 0

    # ---------------- Display helpers ----------------

    def _pil_from_cv(self, img_cv):
        rgb = cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB)
        return Image.fromarray(rgb)

    def load_image(self, path):
        try:
            arr = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
            if arr is None:
                raise IOError('Cannot read image')
            if arr.ndim == 2:
                arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
            if arr.shape[2] == 4:
                arr = cv2.cvtColor(arr, cv2.COLOR_BGRA2BGR)
            # save original copy (for reset)
            self.orig_cv = arr.copy()
            # working image starts as original
            self.img_cv = arr.copy()
            self.set_zoom(1.0)
            self._show_original()
            self._apply_and_show()
            self._set_status(f'Loaded: {os.path.basename(path)}')
        except Exception as e:
            messagebox.showerror('Load failed', str(e))

    def _show_original(self):
        if self.img_cv is None:
            self.orig_canvas.delete('all'); return
        pil = self._pil_from_cv(self.img_cv)
        w, h = pil.size
        pil = pil.resize((int(w*self.current_zoom), int(h*self.current_zoom)), Image.LANCZOS)
        self.orig_tk = ImageTk.PhotoImage(pil)
        self.orig_canvas.delete('all')
        self.orig_canvas.create_image(self.orig_canvas.winfo_width()//2, self.orig_canvas.winfo_height()//2, image=self.orig_tk, anchor='center')

    def _show_processed(self):
        if self.processed_cv is None:
            self.proc_canvas.delete('all'); self._draw_color_histogram(None); return
        pil = self._pil_from_cv(self.processed_cv)
        w, h = pil.size
        pil = pil.resize((int(w*self.current_zoom), int(h*self.current_zoom)), Image.LANCZOS)
        self.proc_tk = ImageTk.PhotoImage(pil)
        self.proc_canvas.delete('all')
        self.proc_canvas.create_image(self.proc_canvas.winfo_width()//2, self.proc_canvas.winfo_height()//2, image=self.proc_tk, anchor='center')
        # update histogram
        self._draw_color_histogram(self.processed_cv)

    # ---------------- Histogram (RGB) ----------------

    def _draw_color_histogram(self, img_cv):
        c = self.hist_canvas
        c.delete('all')
        # obtain actual canvas pixel size; fallback to config values
        try:
            w = c.winfo_width() or int(c['width'])
            h = c.winfo_height() or int(c['height'])
        except Exception:
            w, h = int(c['width']), int(c['height'])
        # ensure canvas scrollregion large enough
        self.hist_canvas.config(scrollregion=(0,0,max(800,w),max(400,h)))
        c.create_rectangle(0,0,w,h, fill='#ffffff', outline='')
        if img_cv is None:
            return
        chans = cv2.split(img_cv)  # B, G, R
        colors = ((255,0,0), (0,255,0), (0,0,255))  # BGR order for cv2
        maxv = 0
        hists = []
        for ch in chans:
            hist = cv2.calcHist([ch], [0], None, [256], [0,256]).flatten()
            hists.append(hist)
            maxv = max(maxv, hist.max())
        maxv = maxv + 1e-9
        bar_w = max(2, w / 256.0)
        for idx, hist in enumerate(hists):
            norm = hist / maxv
            for i in range(256):
                x0 = int(i * bar_w)
                x1 = int((i+1) * bar_w)
                y = int((1.0 - norm[i]) * (h-6))
                b,g,r = colors[idx]
                color = f'#{r:02x}{g:02x}{b:02x}'
                c.create_rectangle(x0, y, x1, h, outline=color, fill=color)

    # ---------------- Processing pipeline ----------------

    def on_option_change(self):
        self.debouncer.call()

    def _apply_and_show(self):
        threading.Thread(target=self._apply_processing, daemon=True).start()

    def _apply_processing(self):
        if self.img_cv is None:
            return
        self._set_status('Processing...')
        img = self.img_cv.copy()

        # deskew
        if self.var_deskew.get():
            img = deskew_image(img)

        # smoothing
        method = self.smooth_combo.get()
        k = max(1, int(self.k_var.get()) | 1)
        sigma = float(self.sigma_var.get())
        if method != 'none':
            if img.ndim == 3 and method in ('gaussian', 'bilateral'):
                img = smooth_image(img, method=method, ksize=k, sigma=sigma)
            else:
                tmp = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                tmp = smooth_image(tmp, method=method, ksize=k, sigma=sigma)
                img = cv2.cvtColor(tmp, cv2.COLOR_GRAY2BGR)

        # contrast & brightness
        alpha = float(self.contrast_var.get())
        beta = int(self.brightness_var.get())
        img = cv2.convertScaleAbs(img, alpha=alpha, beta=beta)

        # CLAHE
        if self.var_clahe.get():
            clip = float(self.clahe_clip.get())
            tiles = int(self.clahe_tiles.get())
            img = apply_clahe(img, clip=clip, tiles=(tiles, tiles))

        # grayscale
        if self.var_gray.get():
            g = to_grayscale(img)
            img = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)

        # edges (if forced by preset)
        if getattr(self, 'force_canny', False):
            t1 = int(self.t1_var.get()); t2 = int(self.t2_var.get())
            img = canny_edges(img, t1, t2)
            self.force_canny = False

        self.processed_cv = img
        psnr = compute_psnr(self.img_cv, self.processed_cv)
        psnr_text = '' if psnr is None else ('PSNR: \u221E' if psnr==float('inf') else f'PSNR: {psnr:.2f} dB')
        self._set_status(f'Ready — {psnr_text}')
        self.root.after(0, self._show_original)
        self.root.after(0, self._show_processed)

    def apply_preset(self, name):
        if name == 'doc':
            self.var_deskew.set(True)
            self.smooth_combo.set('median')
            self.k_var.set(3)
            self.var_gray.set(True)
            self.force_canny = False
            self.contrast_var.set(1.1)
            self.brightness_var.set(5)
            self.var_clahe.set(True)
            self.clahe_clip.set(2.0)
            self.clahe_tiles.set(8)
        elif name == 'photo':
            self.var_deskew.set(False)
            self.smooth_combo.set('gaussian')
            self.k_var.set(5)
            self.sigma_var.set(1.0)
            self.var_gray.set(False)
            self.force_canny = False
            self.contrast_var.set(1.15)
            self.brightness_var.set(2)
            self.var_clahe.set(False)
        elif name == 'edges':
            self.force_canny = True
            self.smooth_combo.set('none')
            self.var_gray.set(False)
            self.contrast_var.set(1.0)
            self.brightness_var.set(0)
            self.var_clahe.set(False)
        self.on_option_change()

    # ---------------- Reset functions ----------------

    def reset_image(self):
        if not hasattr(self, 'orig_cv') or self.orig_cv is None:
            messagebox.showwarning('No original', 'No original image to reset to. Load an image first.')
            return
        self.img_cv = self.orig_cv.copy()
        self.set_zoom(1.0)
        self._apply_and_show()
        self._set_status('Image reset to original')

    def reset_all(self):
        if not hasattr(self, 'orig_cv') or self.orig_cv is None:
            messagebox.showwarning('No original', 'No original image to reset to. Load an image first.')
            return
        self.img_cv = self.orig_cv.copy()
        # reset controls
        self.contrast_var.set(1.0)
        self.brightness_var.set(0)
        self.smooth_combo.set('none')
        self.k_var.set(5)
        self.sigma_var.set(1.0)
        self.var_clahe.set(False)
        self.clahe_clip.set(2.0)
        self.clahe_tiles.set(8)
        self.var_gray.set(False)
        self.var_deskew.set(False)
        self.force_canny = False
        self.quality_var.set(90)
        self.set_zoom(1.0)
        self._apply_and_show()
        self._set_status('Image and controls reset to defaults')

    def _set_status(self, text):
        self.status_label.config(text=text)

    def zoom(self, factor):
        self.current_zoom *= factor
        if self.current_zoom < 0.2: self.current_zoom = 0.2
        if self.current_zoom > 8.0: self.current_zoom = 8.0
        self._show_original(); self._show_processed()

    def set_zoom(self, value):
        self.current_zoom = value
        self._show_original(); self._show_processed()

    def _export_side_by_side(self, orig_cv, proc_cv, out_path):
        try:
            if orig_cv is None or proc_cv is None:
                return
            o = orig_cv.copy(); p = proc_cv.copy()
            oh, ow = o.shape[:2]; ph, pw = p.shape[:2]
            H = min(oh, ph)
            o_r = cv2.resize(o, (int(ow * (H/oh)), H), interpolation=cv2.INTER_AREA)
            p_r = cv2.resize(p, (int(pw * (H/ph)), H), interpolation=cv2.INTER_AREA)
            gap = 10
            side = np.ones((H, o_r.shape[1] + gap + p_r.shape[1], 3), dtype=np.uint8) * 255
            side[:, :o_r.shape[1], :] = o_r
            side[:, o_r.shape[1]:o_r.shape[1]+gap, :] = 220
            side[:, o_r.shape[1]+gap:, :] = p_r
            pil = Image.fromarray(cv2.cvtColor(side, cv2.COLOR_BGR2RGB))
            draw = ImageDraw.Draw(pil)
            draw.text((10, 10), 'Original', fill=(0,0,0))
            draw.text((o_r.shape[1]+gap+10, 10), 'Processed', fill=(0,0,0))
            pil.save(out_path)
        except Exception as e:
            print('Side-by-side export failed', e)

    def _create_pdf_report(self, side_img_path, out_pdf_path):
        if not REPORTLAB_AVAILABLE:
            print('reportlab not available; skipping PDF')
            return
        try:
            psnr = compute_psnr(self.img_cv, self.processed_cv)
            c = pdfcanvas.Canvas(out_pdf_path, pagesize=A4)
            W, H = A4
            c.setFont('Helvetica-Bold', 16)
            c.drawString(40, H-60, 'Image Processing Report')
            img_reader = ImageReader(side_img_path)
            max_w = W - 80
            max_h = H/2
            iw, ih = img_reader.getSize()
            scale = min(max_w/iw, max_h/ih, 1.0)
            iw2, ih2 = iw*scale, ih*scale
            x = (W - iw2)/2
            y = H - 80 - ih2
            c.drawImage(img_reader, x, y, width=iw2, height=ih2)
            c.setFont('Helvetica', 11)
            psnr_text = 'PSNR: \u221E' if psnr==float('inf') else (f'PSNR: {psnr:.2f} dB' if psnr is not None else 'PSNR: N/A')
            c.drawString(40, y-30, psnr_text)
            params = [
                f'Contrast (alpha): {self.contrast_var.get():.2f}',
                f'Brightness (beta): {self.brightness_var.get()}',
                f'CLAHE: {self.var_clahe.get()} (clip={self.clahe_clip.get():.2f}, tiles={self.clahe_tiles.get()})',
                f'Smoothing: {self.smooth_combo.get()} k={self.k_var.get()} sigma={self.sigma_var.get():.2f}',
                f'Deskew: {self.var_deskew.get()}',
            ]
            y2 = y-60
            for p in params:
                c.drawString(60, y2, '- ' + p)
                y2 -= 18
            c.showPage()
            c.save()
        except Exception as e:
            print('PDF creation failed', e)

    def auto_contrast(self):
        if self.img_cv is None:
            return
        try:
            pil = self._pil_from_cv(self.img_cv)
            pil2 = ImageOps.autocontrast(pil, cutoff=0)
            arr = np.array(pil2)[:, :, ::-1].copy()
            self.img_cv = arr
            self._apply_and_show()
        except Exception as e:
            messagebox.showerror('Auto-contrast error', str(e))

    def on_export_pdf(self):
        if self.processed_cv is None or self.img_cv is None:
            messagebox.showwarning('No images', 'Load and process an image first.')
            return
        if not REPORTLAB_AVAILABLE:
            messagebox.showwarning('Missing dependency', 'reportlab not installed. PDF export unavailable.')
            return
        fn = filedialog.asksaveasfilename(defaultextension='.pdf', filetypes=[('PDF','*.pdf')])
        if not fn:
            return
        try:
            base = os.path.splitext(fn)[0]
            tmp_img = f"{base}_report_side.jpg"
            self._export_side_by_side(self.img_cv, self.processed_cv, tmp_img)
            self._create_pdf_report(tmp_img, fn)
            os.remove(tmp_img)
            messagebox.showinfo('PDF Created', f'PDF report saved to:\\n{fn}')
        except Exception as e:
            messagebox.showerror('PDF error', str(e))

def main():
    root = tk.Tk()
    app = CVApp(root)
    root.mainloop()

if __name__ == '__main__':
    main()
