import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_wine
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

# 1. Khởi tạo và tải dữ liệu Rượu vang
wine_data = load_wine()
X = pd.DataFrame(wine_data.data, columns=wine_data.feature_names)

print("="*40)
print("KHÁM PHÁ DỮ LIỆU (EDA)")
print(f"Số lượng mẫu: {X.shape[0]} chai rượu")
print(f"Số lượng đặc trưng hóa học: {X.shape[1]} biến")
print("="*40)

# 2. Tiền xử lý: Chuẩn hóa dữ liệu (Z-score Standardization)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 3. Tìm số cụm tối ưu K bằng Phương pháp Khuỷu tay (Elbow Method)
inertia_values = []
K_range = range(1, 11)

for k in K_range:
    # Tham số n_init=10 giúp tránh cảnh báo (warning) của thư viện
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(X_scaled)
    inertia_values.append(kmeans.inertia_)

# --- BẮT ĐẦU VẼ BIỂU ĐỒ (VISUALIZATION) ---
# Thiết lập khung vẽ gồm 2 biểu đồ đặt cạnh nhau
plt.figure(figsize=(14, 5))

# Biểu đồ 1: Đường cong Khuỷu tay
plt.subplot(1, 2, 1)
plt.plot(K_range, inertia_values, marker='o', linestyle='-', color='#d35400')
plt.title('Phương pháp Khuỷu tay (Elbow Method)')
plt.xlabel('Số lượng cụm (K)')
plt.ylabel('Sai số nội cụm (Inertia)')
# Vẽ đường gióng làm nổi bật điểm khuỷu tay tại K=3
plt.axvline(x=3, color='grey', linestyle='--', alpha=0.7)
plt.annotate('Điểm vàng (Elbow)\nK = 3', xy=(3, inertia_values[2]), xytext=(4, inertia_values[2] + 1000),
             arrowprops=dict(facecolor='black', arrowstyle='->'))
plt.grid(True, linestyle=':', alpha=0.6)

# 4. Chốt mô hình với K=3 và huấn luyện
optimal_k = 3
kmeans_final = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
clusters = kmeans_final.fit_predict(X_scaled)

# 5. Giảm chiều dữ liệu bằng PCA để vẽ trên mặt phẳng 2D
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

# Biểu đồ 2: Bản đồ Phân cụm (Scatter Plot)
plt.subplot(1, 2, 2)
scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1], c=clusters, cmap='viridis', edgecolors='k', s=60)
plt.title('Bản đồ Phân cụm Rượu vang sau khi dùng PCA')
plt.xlabel('Thành phần chính 1 (Bao hàm nhiều Phương sai nhất)')
plt.ylabel('Thành phần chính 2')
plt.grid(True, linestyle=':', alpha=0.6)

# Căn chỉnh lại lề và hiển thị
plt.tight_layout()

# Lưu biểu đồ thành file ảnh để nộp kèm báo cáo (Điểm cộng cực lớn)
plt.savefig('Bieu_Do_Phan_Cum_Wine.png', dpi=300)
print("\n[Thành công] Mô hình đã chạy xong!")
print("[Thông báo] Đã xuất biểu đồ chuyên nghiệp ra file 'Bieu_Do_Phan_Cum_Wine.png'")

# Hiển thị biểu đồ lên màn hình
plt.show()