# 1. CARGA DEL DATASET
# Descarga el archivo de Kaggle y asegúrate de que esté en tu directorio de trabajo
df <- read.csv("mall_customers/Mall_Customers.csv")
head(df)

# 2. EXPLORACIÓN Y LIMPIEZA
dim(df)
str(df)
summary(df)

# Renombrar columnas para facilitar manejo
colnames(df) <- c("CustomerID", "Gender", "Age", "AnnualIncome", "SpendingScore")

# Codificar Género (Masculino = 1, Femenino = 0)
df$Gender <- ifelse(df$Gender == "Male", 1, 0)

# Normalizar variables clave (Ingresos y Puntuación de Gasto)
df_scaled <- scale(df[, c("AnnualIncome", "SpendingScore")])
df_scaled
# 3. ENTRENAMIENTO DE MODELOS
library(cluster)
library(ggplot2)

# --- K-Means ---
set.seed(123)
wss <- sapply(1:6, function(k){kmeans(df_scaled, k, nstart=20)$tot.withinss})
plot(1:6, wss, type="b", main="Método del Codo", xlab="Clusters", ylab="WSS") # Codo suele ser 5

k_optimo <- 5 
km_res <- kmeans(df_scaled, centers = k_optimo, nstart = 25)
df$cluster_km <- as.factor(km_res$cluster)

# --- Clustering Jerárquico ---
dist_mat <- dist(df_scaled, method = "euclidean")
hc_res <- hclust(dist_mat, method = "ward.D")
plot(hc_res, main = "Dendrograma")

# Cortar en 5 clusters para comparar equitativamente
hc_clusters <- cutree(hc_res, k = 5)
df$cluster_hc <- as.factor(hc_clusters)

# 4. EVALUACIÓN DE MODELOS (Métrica de Silueta)
sil_km <- silhouette(km_res$cluster, dist_mat)
sil_hc <- silhouette(hc_clusters, dist_mat)

cat("Promedio Silueta K-Means:", mean(sil_km[, 3]), "\n")
cat("Promedio Silueta Jerárquico:", mean(sil_hc[, 3]), "\n")

# 5. ANÁLISIS DESCRIPTIVO Y VISUALIZACIÓN
# Resumen descriptivo para K-Means (Suele ser el más alto)
perfiles <- aggregate(df[, 2:5], list(df$cluster_km), mean)
print(perfiles)

# Visualización K-Means
ggplot(df, aes(x = AnnualIncome, y = SpendingScore, color = cluster_km)) +
  geom_point(size = 3) +
  labs(title = "Segmentación de Clientes (K-Means)", x = "Ingreso Anual", y = "Puntaje Gasto") +
  theme_minimal()
