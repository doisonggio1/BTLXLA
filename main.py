import cv2
import numpy as np
from skimage.color import rgb2gray
from skimage.io import imread, imsave
from skimage import filters
from scipy import ndimage
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from PIL import Image, ImageTk


# Bước 2: Chuyển ảnh sang xám
def convert_to_gray(image_path):
    img = imread(image_path)  # Đọc ảnh
    gray = rgb2gray(img)      # Chuyển đổi thành ảnh xám
    return gray


# Bước 3: Áp dụng bộ lọc Laplacian để làm sắc nét ảnh
def laplacian_sharpening(gray_image):
    laplacian = filters.laplace(gray_image)  # Áp dụng bộ lọc Laplacian
    sharpened_image = np.clip(laplacian + gray_image, 0, 1)  # Cộng ảnh gốc và ảnh sau khi áp dụng Laplacian
    return sharpened_image


# Bước 4: Áp dụng bộ lọc Sobel (phát hiện biên)
def sobel_edge_detection(gray_image):
    sobel_x = filters.sobel_h(gray_image)  # Phát hiện biên theo chiều ngang
    sobel_y = filters.sobel_v(gray_image)  # Phát hiện biên theo chiều dọc
    sobel_edges = np.hypot(sobel_x, sobel_y)  # Độ lớn gradient tổng hợp từ cả hai chiều
    sobel_edges = np.clip(sobel_edges, 0, 1)  # Giới hạn giá trị trong phạm vi [0, 1]
    return sobel_edges


# Bước 5: Áp dụng bộ lọc Laplacian of Gaussian (LoG)
def log_edge_detection(gray_image, sigma=1):
    img_log = ndimage.gaussian_laplace(gray_image, sigma=sigma)  # Áp dụng bộ lọc LoG
    img_log = np.clip(img_log, 0, 1)  # Giới hạn giá trị pixel
    return img_log


# Tăng độ đậm của nét vẽ
def enhance_sketch_lines(sketch_image):
    """Tăng độ đậm và tương phản của các nét vẽ"""
    if sketch_image.max() <= 1:
        sketch_image = sketch_image.copy()
    else:
        sketch_image = sketch_image.astype(np.float32) / 255.0
    
    sketch_image = np.power(sketch_image, 0.6)  # Gamma correction
    sketch_image = sketch_image * 1.3  # Tăng độ đậm
    sketch_image = np.clip(sketch_image, 0, 1)
    
    return sketch_image


# Bước 6: Tạo hiệu ứng vẽ tay (sketch)
def create_sketch(gray_image, method='sobel', sigma=1, invert=False):
    if method == 'laplacian':
        sketch = laplacian_sharpening(gray_image)
    elif method == 'sobel':
        sketch = sobel_edge_detection(gray_image)
    elif method == 'log':
        sketch = log_edge_detection(gray_image, sigma)
    else:
        raise ValueError("Unknown method: choose from ['laplacian', 'sobel', 'log']")

    sketch = enhance_sketch_lines(sketch)

    if invert:
        sketch = invert_sketch(sketch)

    return sketch


# Đảo ngược màu sắc của ảnh sketch
def invert_sketch(sketch_image):
    if sketch_image.max() <= 1:
        sketch_image = (sketch_image * 255).astype(np.uint8)
    return 255 - sketch_image


# Áp dụng Bilateral Filter
def bilateral_filter(image, d=9, sigma_color=75, sigma_space=75):
    filtered_image = cv2.bilateralFilter(image, d, sigma_color, sigma_space)
    return filtered_image


# Áp dụng Edge Preserving Filter
def edge_preserving_filter(image, sigma_s=60, sigma_r=0.4):
    filtered_image = cv2.edgePreservingFilter(image, flags=1, sigma_s=sigma_s, sigma_r=sigma_r)
    return filtered_image


# Chuyển đổi ảnh numpy sang định dạng để hiển thị trong tkinter
def numpy_to_tkinter_image(np_image, max_size=(800, 600)):
    if np_image.max() <= 1:
        np_image = (np_image * 255).astype(np.uint8)
    
    if len(np_image.shape) == 2:
        np_image = np.stack([np_image] * 3, axis=-1)
    
    height, width = np_image.shape[:2]
    if height > max_size[1] or width > max_size[0]:
        scale = min(max_size[0] / width, max_size[1] / height)
        new_width = int(width * scale)
        new_height = int(height * scale)
        np_image = cv2.resize(np_image, (new_width, new_height))
    
    pil_image = Image.fromarray(np_image)
    return ImageTk.PhotoImage(pil_image)


class ImageEditorApp:
    def __init__(self, root):
        self.root = root
        self.root.title("XLA - Chỉnh Sửa Ảnh")
        self.root.geometry("1200x700")
        
        self.original_image_path = None
        self.gray_image = None
        self.processed_image = None
        self.original_photo = None
        self.processed_photo = None
        
        self.create_widgets()
    
    def create_widgets(self):
        control_frame = tk.Frame(self.root, bg='#f0f0f0', padx=10, pady=10)
        control_frame.pack(fill=tk.X)
        
        btn_choose = tk.Button(control_frame, text="Chọn Ảnh", command=self.choose_image,
                               bg='#4CAF50', fg='white', font=('Arial', 12, 'bold'),
                               padx=20, pady=10, cursor='hand2')
        btn_choose.pack(side=tk.LEFT, padx=5)
        
        options_frame = tk.Frame(control_frame, bg='#f0f0f0')
        options_frame.pack(side=tk.LEFT, padx=20)
        
        tk.Label(options_frame, text="Phương pháp:", bg='#f0f0f0', font=('Arial', 10)).pack(side=tk.LEFT, padx=5)
        self.method_var = tk.StringVar(value='sobel')
        method_combo = ttk.Combobox(options_frame, textvariable=self.method_var,
                                    values=['sobel', 'laplacian', 'log'], width=10, state='readonly')
        method_combo.pack(side=tk.LEFT, padx=5)
        
        self.invert_var = tk.BooleanVar(value=True)
        invert_check = tk.Checkbutton(options_frame, text="Đảo ngược màu", variable=self.invert_var,
                                     bg='#f0f0f0', font=('Arial', 10))
        invert_check.pack(side=tk.LEFT, padx=5)

        # Thêm checkbox cho Bilateral Filter và Edge-Preserving Filter
        self.bilateral_filter_var = tk.BooleanVar()
        bilateral_check = tk.Checkbutton(options_frame, text="Bilateral Filter", variable=self.bilateral_filter_var,
                                         bg='#f0f0f0', font=('Arial', 10))
        bilateral_check.pack(side=tk.LEFT, padx=5)

        self.edge_preserving_var = tk.BooleanVar()
        edge_check = tk.Checkbutton(options_frame, text="Edge Preserving Filter", variable=self.edge_preserving_var,
                                    bg='#f0f0f0', font=('Arial', 10))
        edge_check.pack(side=tk.LEFT, padx=5)
        
        btn_process = tk.Button(control_frame, text="Xử Lý Ảnh", command=self.process_image,
                               bg='#2196F3', fg='white', font=('Arial', 12, 'bold'),
                               padx=20, pady=10, cursor='hand2')
        btn_process.pack(side=tk.LEFT, padx=5)
        
        btn_save = tk.Button(control_frame, text="Lưu Ảnh", command=self.save_image,
                            bg='#FF9800', fg='white', font=('Arial', 12, 'bold'),
                            padx=20, pady=10, cursor='hand2')
        btn_save.pack(side=tk.LEFT, padx=5)
        
        image_frame = tk.Frame(self.root)
        image_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        original_frame = tk.LabelFrame(image_frame, text="Ảnh Gốc", font=('Arial', 12, 'bold'))
        original_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5)
        
        self.original_label = tk.Label(original_frame, text="Chưa có ảnh", bg='white',
                                       font=('Arial', 14), fg='gray')
        self.original_label.pack(fill=tk.BOTH, expand=True)
        
        processed_frame = tk.LabelFrame(image_frame, text="Ảnh Đã Xử Lý", font=('Arial', 12, 'bold'))
        processed_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5)
        
        self.processed_label = tk.Label(processed_frame, text="Chưa xử lý", bg='white',
                                         font=('Arial', 14), fg='gray')
        self.processed_label.pack(fill=tk.BOTH, expand=True)
    
    def choose_image(self):
        image_path = filedialog.askopenfilename(
            title="Chọn ảnh",
            filetypes=[("Image Files", "*.jpg;*.jpeg;*.png;*.bmp;*.tif")]
        )
        if image_path:
            self.original_image_path = image_path
            self.load_and_display_original()
            self.processed_image = None
            self.processed_label.config(image='', text="Chưa xử lý", bg='white')
    
    def load_and_display_original(self):
        if not self.original_image_path:
            return
        
        try:
            img = imread(self.original_image_path)
            if len(img.shape) == 2:
                img = np.stack([img] * 3, axis=-1)
            elif img.shape[2] == 4:
                img = img[:, :, :3]
            
            self.original_photo = numpy_to_tkinter_image(img)
            self.original_label.config(image=self.original_photo, text='')
            
            self.gray_image = convert_to_gray(self.original_image_path)
            
        except Exception as e:
            messagebox.showerror("Lỗi", f"Không thể đọc ảnh: {str(e)}")
    
    def process_image(self):
        if self.gray_image is None:
            messagebox.showwarning("Cảnh báo", "Vui lòng chọn ảnh trước!")
            return
        
        try:
            method = self.method_var.get()
            invert = self.invert_var.get()
            apply_bilateral_filter = self.bilateral_filter_var.get()
            apply_edge_preserving = self.edge_preserving_var.get()

            self.processed_image = create_sketch(self.gray_image, method=method, invert=invert)

            if apply_bilateral_filter:
                self.processed_image = bilateral_filter(self.processed_image)

            if apply_edge_preserving:
                self.processed_image = edge_preserving_filter(self.processed_image)

            self.processed_photo = numpy_to_tkinter_image(self.processed_image)
            self.processed_label.config(image=self.processed_photo, text='')
            
            messagebox.showinfo("Thành công", "Ảnh đã được xử lý thành công!")
        
        except Exception as e:
            messagebox.showerror("Lỗi", f"Không thể xử lý ảnh: {str(e)}")
    
    def save_image(self):
        if self.processed_image is None:
            messagebox.showwarning("Cảnh báo", "Vui lòng xử lý ảnh trước khi lưu!")
            return
        
        try:
            file_path = filedialog.asksaveasfilename(
                title="Lưu ảnh",
                defaultextension=".png",
                filetypes=[("PNG files", "*.png"), ("JPEG files", "*.jpg"), ("All files", "*.*")]
            )
            
            if file_path:
                save_image = self.processed_image.copy()
                if save_image.max() <= 1:
                    save_image = (save_image * 255).astype(np.uint8)
                else:
                    save_image = save_image.astype(np.uint8)
                
                imsave(file_path, save_image)
                messagebox.showinfo("Thành công", f"Ảnh đã được lưu tại:\n{file_path}")
                
        except Exception as e:
            messagebox.showerror("Lỗi", f"Không thể lưu ảnh: {str(e)}")


# Main function
def main():
    root = tk.Tk()
    app = ImageEditorApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
