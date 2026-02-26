

# ==============================================================================
# PROYECTO: SEGMENTACIÓN DE CLIENTES (MALL CUSTOMERS)
# ==============================================================================

# 1. CARGA Y LIMPIEZA DEL DATASET ----------------------------------------------
df <- read.csv("Mall_Customers.csv")

# Exploración inicial
dim(df)
str(df)
summary(df)
any(is.na(df)) # Verificación de nulos

# Renombrado de columnas
colnames(df) <- c("CustomerID", "Gender", "Age", "AnnualIncome", "SpendingScore")

# Codificación de Gender (1: Male, 0: Female)
df$Gender <- ifelse(df$Gender == "Male", 1, 0)

# Normalización y almacenamiento en el dataframe original (Sugerencia de trazabilidad)
df$Income_Scaled <- scale(df$AnnualIncome)
df$Score_Scaled <- scale(df$SpendingScore)

# 2. IMPLEMENTACIÓN DE CLUSTERING ----------------------------------------------
library(cluster)
library(ggplot2)

# Datos para clustering
df_scaled <- df[, c("Income_Scaled", "Score_Scaled")]

# --- K-Means ---
set.seed(123)
wss <- sapply(1:6, function(k) { kmeans(df_scaled, k, nstart=20)$tot.withinss })
plot(1:6, wss, type="b", main="Método del Codo", xlab="Número de Clusters", ylab="WSS")
# Se observa el "codo" en k=5

k_optimo <- 5
km_res <- kmeans(df_scaled, centers = k_optimo, nstart = 25)
df$cluster_km <- as.factor(km_res$cluster)

# --- Clustering Jerárquico ---
dist_mat <- dist(df_scaled, method = "euclidean")
hc_res <- hclust(dist_mat, method = "ward.D")
plot(hc_res, main = "Dendrograma (Método Ward.D)")

hc_clusters <- cutree(hc_res, k = 5)
df$cluster_hc <- as.factor(hc_clusters)

# 3. EVALUACIÓN Y SELECCIÓN DEL MEJOR MODELO -----------------------------------
sil_km <- mean(silhouette(km_res$cluster, dist_mat)[, 3])
sil_hc <- mean(silhouette(hc_clusters, dist_mat)[, 3])

cat("Silueta Media K-Means:", sil_km, "\n")
cat("Silueta Media Jerárquico:", sil_hc, "\n")

# Selección explícita del mejor modelo
if(sil_km > sil_hc) {
  mejor_cluster <- df$cluster_km
  modelo_ganador <- "K-Means"
} else {
  mejor_cluster <- df$cluster_hc
  modelo_ganador <- "Jerárquico"
}
cat("El modelo seleccionado por mejor calidad de silueta es:", modelo_ganador, "\n")

# 4. VISUALIZACIÓN (Ambos modelos según requisito) -----------------------------
# Gráfico K-Means
p1 <- ggplot(df, aes(x = AnnualIncome, y = SpendingScore, color = cluster_km)) +
  geom_point(size = 3) + labs(title = "Clusters K-Means", subtitle = paste("Silueta:", round(sil_km, 3))) +
  theme_minimal()

# Gráfico Jerárquico
p2 <- ggplot(df, aes(x = AnnualIncome, y = SpendingScore, color = cluster_hc)) +
  geom_point(size = 3) + labs(title = "Clusters Jerárquico", subtitle = paste("Silueta:", round(sil_hc, 3))) +
  theme_minimal()

print(p1)
print(p2)

# 5. ANÁLISIS DESCRIPTIVO E INTERPRETACIÓN -------------------------------------

# Resumen descriptivo para el modelo ganador
resumen_final <- aggregate(df[, c("Age", "AnnualIncome", "SpendingScore")], 
                           by = list(Cluster = mejor_cluster), mean)
print("Resumen de medias por segmento (Modelo Ganador):")
print(resumen_final)

# INTERPRETACIÓN TEXTUAL (Requisito de perfiles):
# Basado en los resultados de k=5:
# Cluster 1: Ingresos altos / Gasto bajo (Ahorradores/Prudentes)
# Cluster 2: Ingresos bajos / Gasto bajo (Bajo perfil)
# Cluster 3: Ingresos medios / Gasto medio (Promedio)
# Cluster 4: Ingresos bajos / Gasto alto (Impulsivos jóvenes)
# Cluster 5: Ingresos altos / Gasto alto (Clientes VIP/Objetivo)
