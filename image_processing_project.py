"""
Image Processing Project  -  ECU
=================================
GUI application (Tkinter) that implements the techniques covered in the labs.

Run:
    pip install numpy matplotlib scikit-image
    python image_processing_project.py

File layout
-----------
Part 1: processing functions (pure NumPy, no GUI)   -> this is what you explain in the discussion
Part 2: the Tkinter GUI                             -> buttons only call the functions of Part 1
"""

import functools
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np
import matplotlib

matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from skimage import io
from skimage.transform import resize

MAX_SIZE = 800  # big images are shrunk so the GUI stays fast


# =====================================================================
# PART 1 : PROCESSING FUNCTIONS
# =====================================================================

# ---------------------------- 1. Image basics -------------------------
def load_image(path):
    """Read an image from disk and return it as uint8 (gray: HxW, color: HxWx3)."""
    img = io.imread(path)
    if img.ndim == 3 and img.shape[2] == 4:      # drop alpha channel
        img = img[..., :3]
    if img.dtype == bool:
        img = img.astype(np.uint8) * 255
    elif img.dtype == np.uint16:
        img = (img // 257).astype(np.uint8)
    elif np.issubdtype(img.dtype, np.floating):
        img = (np.clip(img, 0, 1) * 255).astype(np.uint8)
    elif img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)

    h, w = img.shape[:2]
    if max(h, w) > MAX_SIZE:                     # shrink very large images
        scale = MAX_SIZE / max(h, w)
        new_shape = (int(h * scale), int(w * scale))
        img = resize(img, new_shape, anti_aliasing=True, preserve_range=True).astype(np.uint8)
    return img


def to_gray(img):
    """RGB -> gray using the weighted average from the lab: 0.3 R + 0.59 G + 0.11 B."""
    if img.ndim == 2:
        return img
    r = img[..., 0].astype(np.float64)
    g = img[..., 1].astype(np.float64)
    b = img[..., 2].astype(np.float64)
    return (0.3 * r + 0.59 * g + 0.11 * b).astype(np.uint8)


def threshold(gray, t):
    """Gray -> binary image (0 or 255): pixel > t becomes white."""
    return np.where(gray > t, 255, 0).astype(np.uint8)


# ---------------------------- 2. Point operations ---------------------
POINT_OPS = ["Addition", "Subtraction", "Multiplication", "Division",
             "Complement", "Brightness (+/- C)"]


def point_operation(gray, op, c):
    """y = f(x) applied on every pixel, then clipped to [0, 255]."""
    g = gray.astype(np.float64)          # float avoids uint8 overflow
    if op == "Addition":
        out = g + c
    elif op == "Subtraction":
        out = g - c
    elif op == "Multiplication":
        out = g * c
    elif op == "Division":
        if c == 0:
            raise ValueError("Cannot divide by zero.")
        out = g / c
    elif op == "Complement":
        out = 255 - g
    else:                                # brightness adjustment: add a signed constant
        out = g + c
    return np.clip(out, 0, 255).astype(np.uint8)


# ---------------------------- 3. Histogram processing -----------------
def compute_histogram(gray):
    """Number of pixels for each gray level 0..255."""
    return np.bincount(gray.ravel(), minlength=256)


def histogram_stretching(gray):
    """new = (old - Imin) * 255 / (Imax - Imin)"""
    i_min = int(gray.min())
    i_max = int(gray.max())
    if i_max == i_min:
        return gray.copy()
    out = (gray.astype(np.float64) - i_min) * 255.0 / (i_max - i_min)
    return np.clip(out, 0, 255).astype(np.uint8)


def match_images(a, b):
    """Make image b the same size and the same number of channels as image a."""
    if b.shape[:2] != a.shape[:2]:
        b = resize(b, a.shape[:2], anti_aliasing=True, preserve_range=True).astype(np.uint8)
    if a.ndim == 3 and b.ndim == 2:
        b = np.stack([b, b, b], axis=-1)
    elif a.ndim == 2 and b.ndim == 3:
        b = to_gray(b)
    return b


def add_images(a, b):
    """Image blending by addition: a + b (clipped at 255)."""
    b = match_images(a, b)
    return np.clip(a.astype(np.int32) + b.astype(np.int32), 0, 255).astype(np.uint8)


def weighted_blend(a, b, alpha):
    """Weighted blending: alpha * a + (1 - alpha) * b."""
    b = match_images(a, b)
    out = alpha * a.astype(np.float64) + (1 - alpha) * b.astype(np.float64)
    return np.clip(out, 0, 255).astype(np.uint8)


# ---------------------------- 4. Neighborhood operations --------------
def neighborhood_stack(img, k):
    """
    Pads the image (replicating the border) and returns k*k shifted copies of it,
    stacked in one array of shape (k*k, H, W).
    Slice [:, y, x] = the whole k x k neighborhood of pixel (y, x).
    """
    pad = k // 2
    padded = np.pad(img, pad, mode="edge")
    h, w = img.shape
    return np.stack([padded[i:i + h, j:j + w] for i in range(k) for j in range(k)], axis=0)


def mean_filter(gray, k=3):
    return neighborhood_stack(gray, k).mean(axis=0).astype(np.uint8)


def median_filter(gray, k=3):
    return np.median(neighborhood_stack(gray, k), axis=0).astype(np.uint8)


def min_filter(gray, k=3):
    return neighborhood_stack(gray, k).min(axis=0)


def max_filter(gray, k=3):
    return neighborhood_stack(gray, k).max(axis=0)


# ---------------------------- 5. Spatial filtering --------------------
KERNELS = {
    "Sharpen":           [[0, -1, 0], [-1, 5, -1], [0, -1, 0]],
    "Laplacian (edges)": [[0, 1, 0], [1, -4, 1], [0, 1, 0]],
    "Sobel X":           [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
    "Sobel Y":           [[-1, -2, -1], [0, 0, 0], [1, 2, 1]],
}


def convolve(gray, kernel):
    """
    2D convolution: the kernel is flipped, then slid over the image and
    out(y, x) = sum( kernel * neighborhood ).
    Kernels that sum to 0 (edge detectors) give negative values -> we take abs().
    """
    kernel = np.asarray(kernel, dtype=np.float64)
    k = kernel.shape[0]
    flipped = kernel[::-1, ::-1]
    pad = k // 2
    padded = np.pad(gray.astype(np.float64), pad, mode="edge")
    h, w = gray.shape
    out = np.zeros((h, w), dtype=np.float64)
    for i in range(k):
        for j in range(k):
            out += flipped[i, j] * padded[i:i + h, j:j + w]
    if abs(kernel.sum()) < 1e-9:
        out = np.abs(out)
    return np.clip(out, 0, 255).astype(np.uint8)


def average_smoothing(gray, k=3):
    """Convolution with a k x k kernel full of 1/(k*k)."""
    kernel = np.ones((k, k)) / (k * k)
    return convolve(gray, kernel)


def gaussian_kernel(k, sigma):
    """G(x, y) = exp(-(x^2 + y^2) / (2 sigma^2)), normalized so the sum is 1."""
    ax = np.arange(k) - k // 2
    xx, yy = np.meshgrid(ax, ax)
    g = np.exp(-(xx ** 2 + yy ** 2) / (2.0 * sigma ** 2))
    return g / g.sum()


def gaussian_smoothing(gray, k=5, sigma=1.0):
    return convolve(gray, gaussian_kernel(k, sigma))


# ---------------------------- 6. Image restoration --------------------
def add_salt_pepper(gray, amount):
    """amount = fraction of corrupted pixels; half become black (pepper), half white (salt)."""
    out = gray.copy()
    rnd = np.random.random(gray.shape)
    out[rnd < amount / 2] = 0
    out[(rnd >= amount / 2) & (rnd < amount)] = 255
    return out


def remove_salt_pepper(gray, k=3):
    """The median filter is the classic cure for salt & pepper noise."""
    return median_filter(gray, k)


# ---------------------------- 7. Morphological operations -------------
# These work on binary images (0 / 255) with a k x k square structuring element.
def dilation(binary, k=3):
    return neighborhood_stack(binary, k).max(axis=0)


def erosion(binary, k=3):
    return neighborhood_stack(binary, k).min(axis=0)


def opening(binary, k=3):
    """erosion followed by dilation (removes small white objects)."""
    return dilation(erosion(binary, k), k)


def closing(binary, k=3):
    """dilation followed by erosion (fills small black holes)."""
    return erosion(dilation(binary, k), k)


# ---------------------------- 8. Segmentation -------------------------
def otsu_threshold(gray):
    """
    Otsu: choose the threshold t that maximizes the between-class variance
        sigma_b^2(t) = (mu_T * w0(t) - mu(t))^2 / (w0(t) * (1 - w0(t)))
    """
    hist = compute_histogram(gray).astype(np.float64)
    p = hist / hist.sum()
    levels = np.arange(256)
    w0 = np.cumsum(p)                    # probability of the "dark" class
    mu = np.cumsum(p * levels)           # cumulative mean
    mu_t = mu[-1]                        # total mean
    with np.errstate(divide="ignore", invalid="ignore"):
        sigma_b = (mu_t * w0 - mu) ** 2 / (w0 * (1 - w0))
    sigma_b = np.nan_to_num(sigma_b)
    return int(np.argmax(sigma_b))


def floyd_steinberg(gray):
    """
    Error-diffusion dithering: quantize each pixel to 0/255 and push the
    error to the neighbors that are not processed yet:
              X   7/16
        3/16 5/16 1/16
    """
    img = gray.astype(np.float64).tolist()   # python lists are faster for pixel loops
    h, w = gray.shape
    for y in range(h):
        row = img[y]
        for x in range(w):
            old = row[x]
            new = 255.0 if old >= 128 else 0.0
            row[x] = new
            err = old - new
            if x + 1 < w:
                row[x + 1] += err * 7 / 16
            if y + 1 < h:
                nxt = img[y + 1]
                if x > 0:
                    nxt[x - 1] += err * 3 / 16
                nxt[x] += err * 5 / 16
                if x + 1 < w:
                    nxt[x + 1] += err * 1 / 16
    return np.array(img).astype(np.uint8)


# =====================================================================
# PART 2 : GRAPHICAL USER INTERFACE
# =====================================================================
def guarded(fn):
    """Decorator: makes sure an image is loaded and shows errors in a message box."""
    @functools.wraps(fn)
    def wrapper(self, *args, **kwargs):
        if self.img is None:
            messagebox.showinfo("No image", "Please load an image first (Load Image button).")
            return None
        try:
            return fn(self, *args, **kwargs)
        except Exception as e:  # show any problem to the user instead of crashing
            messagebox.showerror("Error", str(e))
            return None
    return wrapper


# ---------------------------------------------------------------------
# Colors and fonts  (change them here to re-theme the whole application)
# ---------------------------------------------------------------------
BG = "#fbf1e6"        # cream      - window background
PANEL = "#fffaf4"     # light cream - side panels
CARD = "#fcd9c3"      # peach      - buttons
HOVER = "#f8c3a4"     # darker peach (button under the mouse)
INPUT = "#fffdf9"     # inputs (combobox / entry)
BORDER = "#f0cdb7"    # soft peach borders
ACCENT = "#9b64a8"    # mauve      - main color
ACCENT_L = "#7d4a8a"  # deep mauve - section titles
ROSE = "#d9628f"      # rose       - highlights
TEXT = "#4a2f40"      # dark plum
MUTED = "#8c7082"
PLOT_BG = "#fff6ec"   # background of the image area
FONT = ("Helvetica", 12)
FONT_B = ("Helvetica", 12, "bold")

PAGES = [("basics", "Basics"), ("point", "Point Operations"), ("hist", "Histogram"),
         ("filters", "Filters"), ("restore", "Restoration"), ("morph", "Morphology"),
         ("seg", "Segmentation")]


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Image Processing Studio")
        self.geometry("1380x820")
        self.minsize(1100, 700)
        self.configure(bg=BG)

        self.orig = None      # image as loaded (for Reset)
        self.img = None       # current input image
        self.img2 = None      # second image (blending)
        self.result = None    # last result (for Save / Use as input)

        self._setup_style()
        self.status = tk.StringVar(value="Load an image to begin.")
        self._build_toolbar()
        ttk.Label(self, textvariable=self.status, style="Status.TLabel",
                  anchor="w", padding=(14, 6)).pack(side="bottom", fill="x")
        self._build_body()
        self._welcome()

    # ------------------------------------------------------------- style
    def _setup_style(self):
        s = ttk.Style(self)
        s.theme_use("clam")      # 'clam' lets us change colors on macOS too
        s.configure(".", background=PANEL, foreground=TEXT, fieldbackground=CARD, font=FONT)
        s.configure("TFrame", background=PANEL)
        s.configure("Bg.TFrame", background=BG)
        s.configure("TLabel", background=PANEL, foreground=TEXT)
        s.configure("Muted.TLabel", foreground=MUTED, font=("Helvetica", 11))
        s.configure("Title.TLabel", background=BG, foreground=TEXT, font=("Helvetica", 18, "bold"))
        s.configure("Sub.TLabel", background=BG, foreground=MUTED, font=("Helvetica", 11))
        s.configure("Head.TLabel", foreground=TEXT, font=("Helvetica", 16, "bold"))
        s.configure("Status.TLabel", background=BG, foreground=MUTED, font=("Helvetica", 11))

        s.configure("TButton", background=CARD, foreground=TEXT, borderwidth=0,
                    padding=(10, 8), focuscolor=CARD)
        s.map("TButton", background=[("active", HOVER)])
        s.configure("Accent.TButton", background=ACCENT, foreground="white", font=FONT_B)
        s.map("Accent.TButton", background=[("active", ROSE)])
        s.configure("Nav.TButton", background=BG, foreground=MUTED, anchor="w", padding=(14, 11))
        s.map("Nav.TButton", background=[("active", PANEL)], foreground=[("active", TEXT)])
        s.configure("NavOn.TButton", background=PANEL, foreground=ROSE, anchor="w",
                    padding=(14, 11), font=FONT_B)
        s.map("NavOn.TButton", background=[("active", PANEL)])

        s.configure("Card.TLabelframe", background=PANEL, bordercolor=BORDER, relief="solid")
        s.configure("Card.TLabelframe.Label", background=PANEL, foreground=ACCENT_L, font=FONT_B)

        s.configure("TCombobox", fieldbackground=INPUT, background=CARD, foreground=TEXT,
                    arrowcolor=TEXT, bordercolor=BORDER, lightcolor=INPUT, darkcolor=INPUT,
                    padding=5)
        s.map("TCombobox", fieldbackground=[("readonly", INPUT)],
              foreground=[("readonly", TEXT)],
              selectbackground=[("readonly", INPUT)], selectforeground=[("readonly", TEXT)])
        self.option_add("*TCombobox*Listbox.background", INPUT)
        self.option_add("*TCombobox*Listbox.foreground", TEXT)
        self.option_add("*TCombobox*Listbox.selectBackground", ACCENT)
        self.option_add("*TCombobox*Listbox.selectForeground", "white")
        s.configure("TEntry", fieldbackground=INPUT, foreground=TEXT, insertcolor=TEXT,
                    bordercolor=BORDER, padding=6)
        s.configure("Horizontal.TScale", background=ACCENT, troughcolor=BORDER)
        s.map("Horizontal.TScale", background=[("active", ROSE)])

    # ------------------------------------------------------------ layout
    def _build_toolbar(self):
        bar = ttk.Frame(self, style="Bg.TFrame", padding=(16, 12))
        bar.pack(side="top", fill="x")
        box = ttk.Frame(bar, style="Bg.TFrame")
        box.pack(side="left")
        ttk.Label(box, text="Image Processing Studio", style="Title.TLabel").pack(anchor="w")
        ttk.Label(box, text="ECU  |  Image Processing Project", style="Sub.TLabel").pack(anchor="w")

        buttons = [("Load Image", self.load_main, True),
                   ("Load 2nd Image", self.load_second, False),
                   ("Use Result as Input", self.use_result, False),
                   ("Save Result", self.save_result, False),
                   ("Reset", self.reset, False)]
        for text, cmd, accent in reversed(buttons):
            ttk.Button(bar, text=text, command=cmd,
                       style="Accent.TButton" if accent else "TButton").pack(side="right", padx=4)

    def _build_body(self):
        body = ttk.Frame(self, style="Bg.TFrame")
        body.pack(fill="both", expand=True)

        nav = ttk.Frame(body, style="Bg.TFrame", padding=(10, 6))
        nav.pack(side="left", fill="y")
        self.nav_buttons = {}
        for key, label in PAGES:
            b = ttk.Button(nav, text=label, style="Nav.TButton",
                           command=lambda k=key: self.show_page(k))
            b.pack(fill="x", pady=2)
            self.nav_buttons[key] = b

        self.container = ttk.Frame(body, width=350)
        self.container.pack(side="left", fill="y", padx=(0, 10), pady=(0, 10))
        self.container.pack_propagate(False)

        plot_frame = ttk.Frame(body, style="Bg.TFrame")
        plot_frame.pack(side="right", fill="both", expand=True, padx=(0, 10), pady=(0, 10))
        self.fig = Figure(figsize=(8, 6), dpi=100, facecolor=PLOT_BG)
        self.canvas = FigureCanvasTkAgg(self.fig, master=plot_frame)
        widget = self.canvas.get_tk_widget()
        widget.configure(bg=PLOT_BG, highlightthickness=0)
        widget.pack(fill="both", expand=True)

        self.pages = {}
        self._page_basics()
        self._page_point()
        self._page_hist()
        self._page_filters()
        self._page_restore()
        self._page_morph()
        self._page_seg()
        self.show_page("basics")

    def show_page(self, key):
        for k, frame in self.pages.items():
            frame.pack_forget()
            self.nav_buttons[k].configure(style="Nav.TButton")
        self.pages[key].pack(fill="both", expand=True)
        self.nav_buttons[key].configure(style="NavOn.TButton")

    # --------------------------------------------------- small UI helpers
    def _page(self, key, title, subtitle):
        frame = ttk.Frame(self.container, padding=18)
        ttk.Label(frame, text=title, style="Head.TLabel").pack(anchor="w")
        ttk.Label(frame, text=subtitle, style="Muted.TLabel", wraplength=300,
                  justify="left").pack(anchor="w", pady=(2, 12))
        self.pages[key] = frame
        return frame

    @staticmethod
    def _card(parent, title):
        card = ttk.LabelFrame(parent, text=title, style="Card.TLabelframe", padding=10)
        card.pack(fill="x", pady=6)
        return card

    @staticmethod
    def _btn(parent, text, cmd, accent=False):
        b = ttk.Button(parent, text=text, command=cmd,
                       style="Accent.TButton" if accent else "TButton")
        b.pack(fill="x", pady=3)
        return b

    @staticmethod
    def _label(parent, text):
        ttk.Label(parent, text=text, style="Muted.TLabel").pack(anchor="w", pady=(8, 3))

    @staticmethod
    def _combo(parent, var, values):
        c = ttk.Combobox(parent, textvariable=var, values=values, state="readonly")
        c.pack(fill="x")
        return c

    @staticmethod
    def _slider(parent, var, lo, hi, fmt="%.2f"):
        row = ttk.Frame(parent)
        row.pack(fill="x")
        value = ttk.Label(row, text=fmt % var.get(), width=5, anchor="e")
        value.pack(side="right")
        ttk.Scale(row, from_=lo, to=hi, variable=var, orient="horizontal",
                  command=lambda v: value.config(text=fmt % float(v))).pack(
            side="left", fill="x", expand=True)

    # ------------------------------------------------------------- pages
    def _page_basics(self):
        p = self._page("basics", "Image Basics", "Loading, gray / binary conversion and RGB channels.")
        self._btn(p, "Show Original", self.show_original)
        self._btn(p, "Grayscale", self.do_gray)
        self._btn(p, "RGB Channels (R, G, B)", self.do_channels)
        card = self._card(p, "Binary image")
        self._label(card, "Threshold:")
        self.var_thr = tk.DoubleVar(value=128)
        self._slider(card, self.var_thr, 0, 255, "%d")
        self._btn(card, "Convert to Binary", self.do_binary, accent=True)

    def _page_point(self):
        p = self._page("point", "Point Operations", "Each pixel is changed using only its own value.")
        card = self._card(p, "Operation")
        self.var_pop = tk.StringVar(value=POINT_OPS[0])
        self._combo(card, self.var_pop, POINT_OPS)
        self._label(card, "Constant C (e.g. 50, or 2 for multiply / divide):")
        self.var_c = tk.StringVar(value="50")
        ttk.Entry(card, textvariable=self.var_c).pack(fill="x")
        self._btn(card, "Apply", self.do_point, accent=True)

    def _page_hist(self):
        p = self._page("hist", "Histogram Processing", "Histogram, stretching and image blending.")
        card = self._card(p, "Histogram")
        self._btn(card, "Compute Histogram", self.do_hist)
        self._btn(card, "Histogram Stretching", self.do_stretch)
        card = self._card(p, "Blending (needs 2nd image)")
        self._btn(card, "Blend by Addition (A + B)", self.do_add_images)
        self._label(card, "Alpha (weight of the 1st image):")
        self.var_alpha = tk.DoubleVar(value=0.6)
        self._slider(card, self.var_alpha, 0, 1, "%.2f")
        self._btn(card, "Weighted Blending", self.do_weighted, accent=True)

    def _page_filters(self):
        p = self._page("filters", "Filters", "Neighborhood operations and spatial filtering.")
        self._label(p, "Window size (k x k):")
        self.var_k = tk.StringVar(value="3")
        self._combo(p, self.var_k, ["3", "5", "7", "9"])

        card = self._card(p, "Neighborhood operations")
        row1 = ttk.Frame(card)
        row1.pack(fill="x")
        row2 = ttk.Frame(card)
        row2.pack(fill="x")
        for row, name, func in [(row1, "Mean", mean_filter), (row1, "Median", median_filter),
                                (row2, "Minimum", min_filter), (row2, "Maximum", max_filter)]:
            ttk.Button(row, text=name,
                       command=lambda n=name, f=func: self.do_neigh(n, f)).pack(
                side="left", fill="x", expand=True, padx=2, pady=2)

        card = self._card(p, "Spatial filtering")
        self.var_kernel = tk.StringVar(value=list(KERNELS)[0])
        self._combo(card, self.var_kernel, list(KERNELS))
        self._btn(card, "Convolution (3x3 kernel)", self.do_conv)
        self._btn(card, "Average Smoothing", self.do_average)
        self._label(card, "Gaussian sigma:")
        self.var_sigma = tk.DoubleVar(value=1.5)
        self._slider(card, self.var_sigma, 0.5, 5, "%.1f")
        self._btn(card, "Gaussian Smoothing", self.do_gauss)

    def _page_restore(self):
        p = self._page("restore", "Image Restoration", "Salt & pepper noise generation and removal.")
        card = self._card(p, "Noise")
        self._label(card, "Noise amount (fraction of pixels):")
        self.var_noise = tk.DoubleVar(value=0.05)
        self._slider(card, self.var_noise, 0.01, 0.4, "%.2f")
        self._btn(card, "Add Salt & Pepper Noise", self.do_noise)
        self._btn(card, "Remove Noise (Median 3x3)", self.do_denoise)
        self._btn(p, "Demo: add noise, then remove it", self.do_noise_demo, accent=True)
        ttk.Label(p, style="Muted.TLabel", wraplength=300, justify="left",
                  text="Tip: add noise, press 'Use Result as Input', then remove the noise."
                  ).pack(anchor="w", pady=10)

    def _page_morph(self):
        p = self._page("morph", "Morphological Operations",
                       "The image is converted to binary with Otsu's threshold first.")
        self._label(p, "Structuring element size:")
        self.var_mk = tk.StringVar(value="3")
        self._combo(p, self.var_mk, ["3", "5", "7"])
        card = self._card(p, "Operations")
        row1 = ttk.Frame(card)
        row1.pack(fill="x")
        row2 = ttk.Frame(card)
        row2.pack(fill="x")
        for row, name, func in [(row1, "Dilation", dilation), (row1, "Erosion", erosion),
                                (row2, "Opening", opening), (row2, "Closing", closing)]:
            ttk.Button(row, text=name,
                       command=lambda n=name, f=func: self.do_morph(n, f)).pack(
                side="left", fill="x", expand=True, padx=2, pady=2)

    def _page_seg(self):
        p = self._page("seg", "Image Segmentation", "Automatic thresholding and dithering.")
        self._btn(p, "Otsu Thresholding", self.do_otsu, accent=True)
        self._btn(p, "Floyd-Steinberg Dithering", self.do_dither)

    # ----------------------------------------------------------- display
    def show(self, panels, rows, cols):
        """panels: list of dicts {kind: 'img'|'hist', data, title, cmap?, vline?}"""
        self.fig.clear()
        self.fig.set_facecolor(PLOT_BG)
        for n, p in enumerate(panels, start=1):
            ax = self.fig.add_subplot(rows, cols, n)
            ax.set_facecolor(PLOT_BG)
            if p["kind"] == "img":
                data = p["data"]
                if data.ndim == 2:
                    ax.imshow(data, cmap=p.get("cmap", "gray"), vmin=0, vmax=255)
                else:
                    ax.imshow(data)
                ax.axis("off")
            else:
                ax.bar(range(256), p["data"], width=1.0, color=ACCENT)
                if "vline" in p:
                    ax.axvline(p["vline"], color=ROSE, linestyle="--",
                               label="Otsu T = %d" % p["vline"])
                    ax.legend(facecolor=INPUT, edgecolor=BORDER, labelcolor=TEXT)
                ax.set_xlabel("Intensity", color=MUTED)
                ax.set_ylabel("Frequency", color=MUTED)
                ax.tick_params(colors=MUTED)
                for spine in ax.spines.values():
                    spine.set_color(BORDER)
            ax.set_title(p["title"], fontsize=11, color=TEXT, pad=8)
        self.fig.tight_layout(pad=2.0)
        self.canvas.draw()

    @staticmethod
    def _img(data, title, cmap=None):
        p = {"kind": "img", "data": data, "title": title}
        if cmap:
            p["cmap"] = cmap
        return p

    def show_result(self, source, result, title, extra=None):
        """Standard view: input | result."""
        self.result = result
        panels = [self._img(source, "Input"), self._img(result, title)]
        if extra:
            panels.append(extra)
        self.show(panels, 1, len(panels))
        self.status.set("Done: " + title)

    def _welcome(self):
        self.fig.clear()
        self.fig.set_facecolor(PLOT_BG)
        ax = self.fig.add_subplot(111)
        ax.set_facecolor(PLOT_BG)
        ax.axis("off")
        ax.text(0.5, 0.55, "Image Processing Studio", ha="center", va="center",
                fontsize=24, color=TEXT, fontweight="bold")
        ax.text(0.5, 0.45, "Click  'Load Image'  to begin", ha="center", va="center",
                fontsize=14, color=MUTED)
        self.canvas.draw()

    def gray(self):
        return to_gray(self.img)

    # ----------------------------------------------------------- toolbar
    def load_main(self):
        path = filedialog.askopenfilename(
            title="Choose an image",
            filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.jfif"), ("All files", "*.*")])
        if not path:
            return
        try:
            self.orig = load_image(path)
        except Exception as e:
            messagebox.showerror("Error", "Could not open the image:\n%s" % e)
            return
        self.img = self.orig.copy()
        self.result = None
        self.show([self._img(self.img, "Original")], 1, 1)
        kind = "color" if self.img.ndim == 3 else "grayscale"
        self.status.set("Loaded %s image  %dx%d" % (kind, self.img.shape[1], self.img.shape[0]))

    def load_second(self):
        path = filedialog.askopenfilename(
            title="Choose the 2nd image",
            filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.jfif"), ("All files", "*.*")])
        if not path:
            return
        try:
            self.img2 = load_image(path)
        except Exception as e:
            messagebox.showerror("Error", "Could not open the image:\n%s" % e)
            return
        self.status.set("2nd image loaded (used for blending).")

    @guarded
    def save_result(self):
        if self.result is None:
            messagebox.showinfo("Nothing to save", "Apply an operation first.")
            return
        path = filedialog.asksaveasfilename(defaultextension=".png",
                                            filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg")])
        if path:
            io.imsave(path, self.result, check_contrast=False)
            self.status.set("Saved: " + path)

    @guarded
    def use_result(self):
        if self.result is None:
            messagebox.showinfo("No result", "Apply an operation first.")
            return
        self.img = self.result.copy()
        self.show([self._img(self.img, "Current input (previous result)")], 1, 1)
        self.status.set("The result is now the input image. Press Reset to go back to the original.")

    @guarded
    def reset(self):
        self.img = self.orig.copy()
        self.result = None
        self.show([self._img(self.img, "Original")], 1, 1)
        self.status.set("Back to the original image.")

    # ------------------------------------------------------------ basics
    @guarded
    def show_original(self):
        self.show([self._img(self.img, "Current image")], 1, 1)

    @guarded
    def do_gray(self):
        self.show_result(self.img, self.gray(), "Grayscale (0.3R + 0.59G + 0.11B)")

    @guarded
    def do_channels(self):
        if self.img.ndim != 3:
            messagebox.showinfo("Not a color image", "The current image is already grayscale.")
            return
        panels = [self._img(self.img, "Original RGB"),
                  self._img(self.img[..., 0], "Red channel", "Reds"),
                  self._img(self.img[..., 1], "Green channel", "Greens"),
                  self._img(self.img[..., 2], "Blue channel", "Blues")]
        self.show(panels, 2, 2)
        self.status.set("RGB channels extracted.")

    @guarded
    def do_binary(self):
        g = self.gray()
        t = int(round(self.var_thr.get()))
        self.show_result(g, threshold(g, t), "Binary (T = %d)" % t)

    # --------------------------------------------------------- point ops
    @guarded
    def do_point(self):
        op = self.var_pop.get()
        try:
            c = float(self.var_c.get())
        except ValueError:
            messagebox.showerror("Error", "The constant C must be a number.")
            return
        g = self.gray()
        self.show_result(g, point_operation(g, op, c), "%s (C = %s)" % (op, self.var_c.get()))

    # --------------------------------------------------------- histogram
    @guarded
    def do_hist(self):
        g = self.gray()
        self.result = g
        self.show([self._img(g, "Gray image"),
                   {"kind": "hist", "data": compute_histogram(g), "title": "Histogram"}], 1, 2)
        self.status.set("Histogram computed.")

    @guarded
    def do_stretch(self):
        g = self.gray()
        s = histogram_stretching(g)
        self.result = s
        self.show([self._img(g, "Original"),
                   {"kind": "hist", "data": compute_histogram(g), "title": "Original histogram"},
                   self._img(s, "After stretching"),
                   {"kind": "hist", "data": compute_histogram(s), "title": "Stretched histogram"}], 2, 2)
        self.status.set("Histogram stretching done.")

    def _need_second(self):
        if self.img2 is None:
            messagebox.showinfo("2nd image needed", "Use the 'Load 2nd Image' button first.")
            return False
        return True

    @guarded
    def do_add_images(self):
        if not self._need_second():
            return
        out = add_images(self.img, self.img2)
        self.result = out
        self.show([self._img(self.img, "Image A"),
                   self._img(match_images(self.img, self.img2), "Image B"),
                   self._img(out, "A + B")], 1, 3)
        self.status.set("Blending by addition done.")

    @guarded
    def do_weighted(self):
        if not self._need_second():
            return
        a = self.var_alpha.get()
        out = weighted_blend(self.img, self.img2, a)
        self.result = out
        self.show([self._img(self.img, "Image A"),
                   self._img(match_images(self.img, self.img2), "Image B"),
                   self._img(out, "%.2f * A + %.2f * B" % (a, 1 - a))], 1, 3)
        self.status.set("Weighted blending done.")

    # ----------------------------------------------------------- filters
    @guarded
    def do_neigh(self, name, func):
        k = int(self.var_k.get())
        g = self.gray()
        self.show_result(g, func(g, k), "%s filter %dx%d" % (name, k, k))

    @guarded
    def do_conv(self):
        name = self.var_kernel.get()
        g = self.gray()
        self.show_result(g, convolve(g, KERNELS[name]), "Convolution: " + name)

    @guarded
    def do_average(self):
        k = int(self.var_k.get())
        g = self.gray()
        self.show_result(g, average_smoothing(g, k), "Average smoothing %dx%d" % (k, k))

    @guarded
    def do_gauss(self):
        k = int(self.var_k.get())
        s = self.var_sigma.get()
        g = self.gray()
        self.show_result(g, gaussian_smoothing(g, k, s), "Gaussian %dx%d, sigma=%.1f" % (k, k, s))

    # ------------------------------------------------------- restoration
    @guarded
    def do_noise(self):
        g = self.gray()
        amt = self.var_noise.get()
        self.show_result(g, add_salt_pepper(g, amt), "Salt & pepper (%d%%)" % round(amt * 100))

    @guarded
    def do_denoise(self):
        g = self.gray()
        self.show_result(g, remove_salt_pepper(g, 3), "After median filter")

    @guarded
    def do_noise_demo(self):
        g = self.gray()
        noisy = add_salt_pepper(g, self.var_noise.get())
        clean = remove_salt_pepper(noisy, 3)
        self.result = clean
        self.show([self._img(g, "Original"), self._img(noisy, "Noisy"),
                   self._img(clean, "Restored (median)")], 1, 3)
        self.status.set("Noise added and removed.")

    # -------------------------------------------------------- morphology
    @guarded
    def do_morph(self, name, func):
        k = int(self.var_mk.get())
        g = self.gray()
        t = otsu_threshold(g)
        binary = threshold(g, t)
        self.show_result(binary, func(binary, k), "%s (%dx%d)" % (name, k, k))

    # ------------------------------------------------------ segmentation
    @guarded
    def do_otsu(self):
        g = self.gray()
        t = otsu_threshold(g)
        out = threshold(g, t)
        self.result = out
        self.show([self._img(g, "Gray image"),
                   {"kind": "hist", "data": compute_histogram(g), "title": "Histogram", "vline": t},
                   self._img(out, "Otsu result (T = %d)" % t)], 1, 3)
        self.status.set("Otsu threshold = %d" % t)

    @guarded
    def do_dither(self):
        self.status.set("Running Floyd-Steinberg ... please wait")
        self.update_idletasks()
        g = self.gray()
        self.show_result(g, floyd_steinberg(g), "Floyd-Steinberg dithering")


if __name__ == "__main__":
    App().mainloop()
