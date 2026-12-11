# DINOv2: features congelados para clasificación, segmentación y correspondencias

Proyecto 4 de EL7008 Procesamiento Avanzado de Imágenes (Primavera 2026, U. de Chile). Autor: Oscar Poblete M.

Reproducción y extensión de DINOv2 (Oquab et al., TMLR 2024). El ViT siempre está congelado: solo se entrenan clasificadores o cabezas lineales encima. Los notebooks se suben con sus salidas, tal como se ejecutaron.

## Notebooks

- `dinov2_verificacion_entorno.ipynb`: carga de modelos y datos, PCA de parches.
- `dinov2_parte1_knn_lineal_v2.ipynb`: Parte 1, k-NN y clasificador lineal en Pets y Flowers (Tabla 8).
- `dinov2_parte2_kitti_segmentacion.ipynb`: Parte 2.1, cabeza lineal en Kitti vs. U-Net de la Tarea 5.
- `dinov2_parte2_kitti_demo_cpu.ipynb`: demo en vivo de segmentación (CPU).
- `dinov2_parte2_correspondencias.ipynb`: Parte 2.2, correspondencias por vecinos mutuos.
- `demo_correspondencias_sala.ipynb`: demo en vivo de correspondencias.
- `dinov2_parte3_experimentos.ipynb`: Parte 3, pocas muestras, rostros (3 semillas) y registros.

## Cómo ejecutar

1. Abrir el notebook en Google Colab.
2. Entorno de ejecución → Cambiar tipo de entorno → GPU T4 (la demo de Kitti corre en CPU).
3. Entorno de ejecución → Ejecutar todo.

Los modelos se descargan con `torch.hub` (repositorio oficial de DINOv2). Pets, Flowers y Kitti se descargan solos.

Requieren intervención manual:
- Parte 2.1: el checkpoint de la U-Net de la Tarea 5 (`checkpoint_epoch7.pth`, no incluido). Ajustar `RUTA_UNET`, o usar `USAR_UNET = False`.
- Parte 3: subir `db_tarea_3.zip` cuando se pida (dataset del curso, no incluido).
- Demos: la última celda pide subir imágenes. En correspondencias, usar dos objetos distintos de la misma categoría y `USAR_MASCARA = True`.

## Notas

- Los splits de Kitti y rostros usan el código de las Tareas 5 y 3, que depende del orden de `os.listdir`; por eso los números pueden variar entre máquinas. Todos los métodos se comparan sobre las mismas imágenes.
- La demo de Kitti usa ViT-S y 20 épocas en CPU; los resultados oficiales están en el informe.
- En `dinov2_parte2_kitti_segmentacion.ipynb` quedan comentadas las líneas `#NOMBRES_MODELOS = ['dinov2_vits14']` y `#for tipo in ['cuatro']:`. Se usaron para preparar la demo en vivo (solo ViT-S con 4 capas, más rápido en CPU). La configuración activa (ViT-S y ViT-B, última capa y 4 capas, 60 épocas) es la que produce la Tabla III del informe.
- El código se escribió con apoyo de IA (permitido por el enunciado, A.4); el detalle está en el anexo del informe.
- La celda de robustez con 3 semillas de dinov2_parte3_experimentos.ipynb no conserva su salida; los resultados (73,6 ± 0,5, 88,3 ± 1,4 y 90,0 ± 3,0) se reportan en la Sección VI-C del informe.