## 2 · 📊 FER2013: elegir, entender y adaptar el conjunto de datos

<div style="background:#f3efff;border-left:6px solid #6c5ce7;border-radius:10px;padding:14px 18px;margin:6px 0 16px;">
<b style="color:#4a3aa8;">Decisión de diseño.</b> El enunciado propone el género aparente como ejemplo y anima a cambiar de aplicación. Elegimos <b>reconocimiento de emociones</b>: es un problema con 7 clases, permite reacciones ricas y visuales, y existe un corpus estándar que cabe en CPU.
</div>

### Por qué FER2013

| Criterio | FER2013 |
|:--|:--|
| Tamaño | 35 887 imágenes de 48×48 en escala de grises |
| Clases | 7: *angry, disgust, fear, happy, sad, surprise, neutral* |
| Origen | Imágenes “in-the-wild” recolectadas de la web (2013) |
| Ventaja | Precio computacional mínimo: entrenar una CNN es viable sin GPU |
| Limitación | Baja resolución, ruido de etiquetas, fuerte desbalanceo, caras no siempre frontales |

Es un corpus **difícil y realista**: el techo humano ronda el 65–70 %, así que un buen modelo no debe interpretarse como “poca cosa”. Además, su resolución coincide con la de un recorte facial en tiempo real, lo que simplifica el *deployment*.

### Partición oficial (sin fuga)

El corpus se distribuye con la columna `Usage`, que define tres bloques **por identidad**: `Training`, `PublicTest` y `PrivateTest`. Usamos:

| Split | Uso | N |
|:--|:--|--:|
| `Training` | ajuste de pesos y validación cruzada de hiperparámetros | 28 709 |
| `PublicTest` | **validación** (early stopping, elección de modelo) | 3 589 |
| `PrivateTest` | **test final**, tocado una sola vez | 3 589 |

> ⚠️ Es habitual ver tutoriales que hacen `train_test_split` aleatorio sobre las 35 887 imágenes. Eso **mezcla identidades** entre train y test y produce métricas infladas. Aquí respetamos `Usage` y lo dejamos escrito en los metadatos del experimento.

### Desbalanceo

`disgust` tiene 436 ejemplos y `happy` 7 215: una ratio de **16,5×**. Sin corrección, el modelo aprende a ignorar las clases minoritarias. Estrategia:

- `class_weight` inversamente proporcional a la frecuencia (con recorte para no amplificar el ruido de `disgust`).
- Métricas **macro** (F1 medio por clase), no solo *accuracy*.
- Matriz de confusión y F1 por clase para diagnosticar.

### Preprocesado

1. Escala de grises (ya lo está) y normalización a `[0, 1]`.
2. Sin recorte adicional: FER ya está recortado; recortar más eliminaría contexto útil (cejas, mentón).
3. En inferencia, el recorte se obtiene con **landmarks + alineación por ojos** y luego se redimensiona a 48×48 (sección 1.3), para que el dominio de entrada se parezca al de entrenamiento.
4. Aumento de datos **solo en entrenamiento** (flip, rotación, traslación, zoom, brillo, contraste). Nada de aumentar el test.

<div style="background:#fff4f4;border-left:5px solid #e4572e;border-radius:10px;padding:12px 16px;font-size:13px;color:#5b2b20;">
<b>Ética y sesgo.</b> FER2013 está etiquetado por anotadores y sobrerrepresenta rostros occidentales y expresiones prototípicas. Un clasificador de emociones <b>no lee la mente</b>: estima una expresión aparente. Por eso los prototipos se plantean como arte interactivo y no como diagnóstico. Volvemos sobre esto en la sección 6.
</div>
