## 3 · 🧠 Modelo biométrico: de los descriptores clásicos a una CNN propia

<div style="background:#eafaf7;border-left:6px solid #2ec4b6;border-radius:10px;padding:14px 18px;margin:6px 0 16px;">
<b style="color:#0f6f65;">Pregunta de la práctica:</b> ¿qué esquema caracteriza mejor el rostro? En lugar de afirmarlo, lo medimos. <b>Clásicos</b> (píxeles, PCA, HOG, LBP + KNN/SVM), <b>CNN entrenada desde cero</b> y <b>DeepFace</b> (modelo preentrenado de terceros). Todos sobre la misma partición oficial.
</div>

### 3.1 · Los contendientes

| Familia | Modelo | Entrada | Por qué está aquí |
|:--|:--|:--|:--|
| Baseline 0 | Píxeles + KNN (k=5) | 2 304 píxeles | Referencia ingenua: ¿basta la distancia euclídea? |
| Clásico | PCA(150) + KNN | 150 componentes | Autocaras: compresión lineal no supervisada |
| Clásico | PCA(150) + SVM-RBF | 150 componentes | El mismo espacio, frontera no lineal |
| Clásico | HOG + SVM-RBF | 900 dims | Forma local (gradientes), robusto a iluminación |
| Clásico | LBP 3×3 + SVM-RBF | 90 dims | Textura local, barato y muy usado en biometría |
| **Propio** | **CNN residual** | 48×48×1 | Aprende jerarquías espaciales de forma supervisada |
| Terceros | DeepFace (`analyze`) | imagen RGB | Estado del arte “listo para usar”; control externo |

> Los clásicos se ajustan sobre un subconjunto estratificado de **12 000** imágenes de train (por coste de SVM en CPU) y se evalúan sobre las **3 589** de test. La CNN usa las 28 709. La comparación es conservadora con los clásicos y así se indica en la tabla final.

### 3.2 · Arquitectura de la CNN

```text
entrada 48×48×1
   │
   ├─ aumento de datos (solo train): flip · rotación ±5 % · zoom ±7 % · brillo/contraste ±8 %
   │
   ├─ Conv 3×3, 20  + BN + ReLU
   ├─ Bloque residual 20  ── Conv-Conv + atajo identidad ── MaxPool ── Dropout 0,20
   ├─ Bloque residual 40  ── Conv-Conv + atajo 1×1      ── MaxPool ── Dropout 0,27
   ├─ Bloque residual 80  ── Conv-Conv + atajo 1×1      ── MaxPool ── Dropout 0,34
   │
   ├─ GlobalAveragePooling
   ├─ Dense 96 + BN + ReLU + Dropout 0,40
   └─ Dense 7 + softmax
```

≈ **130 000 parámetros** y **≈ 1,7 MB** en disco (formato Keras 3): cabe en cualquier portátil y se ejecuta en CPU.

| Decisión | Valor | Motivo |
|:--|:--|:--|
| Optimizador | Adam, `lr=1e-3` | Convergencia rápida sin *tuning* fino |
| Pérdida | *categorical cross-entropy* (one-hot) + label smoothing 0,05 | Etiquetas ruidosas: evita sobreconfianza |
| Batch | 128 | Mejor rendimiento medido en CPU que 256 (los lotes pequeños caben en caché) |
| Épocas | 18 con *early stopping* (paciencia 6) | Presupuesto acotado; se guarda el mejor `val_loss` |
| Regularización | BN + dropout + augmentación + pesos de clase | Combate overfitting y desbalanceo |
| Pesos de clase | `n/(7·n_c)` recortados a [0,5 · 5] | No amplificar el ruido de `disgust` (436 imágenes) |
| Métrica de selección | `val_loss`; informe con **macro-F1** | Con clases desbalanceadas, `val_accuracy` premia acertar «neutral» |

<div style="background:#f1f5fb;border:1px solid #dbe4f2;border-radius:10px;padding:12px 16px;font-size:13px;color:#33415c;">
<b>Presupuesto de cómputo (medido, no estimado).</b> Este cuaderno se ejecuta en CPU (4 núcleos físicos, sin GPU). Se probaron variantes de anchura y augmentación: la elegida cuesta ≈ <b>4 min/época</b> sobre las 28 709 imágenes, así que 18 épocas ≈ <b>60–75 min</b>. Una CNN de 32 canales con augmentación completa subía a ≈ 8 min/época sin mejora proporcional en validación. El banco de pruebas se resume en esta sección.
</div>

<div style="background:#fff8e6;border-left:5px solid #f4b942;border-radius:10px;padding:12px 16px;font-size:13px;">
<b>Sin fuga y sin trampa.</b> El test (<code>PrivateTest</code>) no se usa para elegir época, umbral ni hiperparámetro. La validación (<code>PublicTest</code>) gobierna el <i>early stopping</i>. La comparación con DeepFace usa exactamente las mismas imágenes.
</div>
