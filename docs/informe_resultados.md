# Informe de resultados y hallazgos: brazo planar con PC

Resultados de los experimentos del benchmark `planar_arm` hasta el 29/12/2026: dos etapas de búsqueda con 2 articulaciones (`sweep_n2`, `stage2_n2`), una primera búsqueda con 3 articulaciones (`sweep_n3`) y las pruebas previas que motivaron esas búsquedas. Cómo funciona cada pieza está en [informe_implementacion.md](informe_implementacion.md); cómo correr y configurar el benchmark, en [benchmark.md](benchmark.md).

Las figuras se regeneran con `python scripts/make_report_figures.py` desde la raíz del repositorio (lee `runs/`, que no está en git).

## Resumen

1. **El modelo directo de PC es tan bueno como el de un MLP.** Con 2 articulaciones, PC llega a 0.034–0.06 cm de RMSE en test y el MLP a 0.04–0.07 cm, con un brazo de 100 cm. Con 512 neuronas, PC tiene el mejor modelo directo de todos los modelos probados.
2. **El cuello de botella de PC es la inferencia (el alcance), no el aprendizaje.** Con los pesos de una red PC y descenso por gradiente directo sobre los ángulos (como el MLP), el alcance llega a lo mismo que el MLP. Relajando las latentes con la dinámica de PC, el mismo modelo necesita 10–100× más pasos.
3. **Normalizar el paso de inferencia por la rigidez de la red (`reach_normalize`) hace estable el alcance de las redes anchas,** que antes divergían. Con eso pc128 llega a 0.04–0.06 cm de mediana y 72–80 % de metas, contra 91–97 % del MLP. El costo son unos 10 000 pasos, contra unos 500 del MLP.
4. **Cuanto más ancha la red PC, peor condicionada la relajación.** pc512 tiene el mejor modelo directo pero a 30 000 pasos sigue a 0.7–3.7 cm de la meta. El MLP no tiene este problema.
5. **Limitar los ángulos articulares ayuda a casi todos los modelos** (codo de un solo lado: una solución por meta). La excepción es pc512, cuya relajación con límites es más lenta. **Muestrear los datos uniformes en el espacio** en vez de en los ángulos tiene un efecto chico y mixto con 2 articulaciones, y en 3 articulaciones mejora apenas, unos 6 % en la mediana.
6. **Con 3 articulaciones todo es 5–10× peor con el mismo presupuesto.**
   - Modelo directo: MLP 0.18 cm, PC 0.25 cm.
   - Alcance a 30 000 pasos: MLP 0.13 cm con 31 % de metas; PC 0.43 cm con 4 %, todavía bajando.
   - El entrenamiento no terminó de converger y es muy ruidoso entre épocas.
7. **Aprender la varianza no tiene sentido con cinemática sin ruido:** las precisiones aprendidas colapsan a 10⁵–10⁸. Para estudiarla hay que agregar ruido a los datos y poner un piso a la varianza.

## 1. Qué se mide

**El brazo:**
- Brazo planar de N articulaciones y 100 cm de largo total, con segmentos iguales.
- Los ángulos son la entrada y la posición de la punta la salida.
- Las redes trabajan en unidades normalizadas, con el alcance = 1. Los errores y la tolerancia se reportan en cm.

**Etapa directa (`forward.*`):** error entre la punta que predice el modelo y la real, sobre 5000 posturas de test.
- `rmse`: raíz del error cuadrático medio.
- `median_error`, `p90_error`: mediana y percentil 90 de la distancia.

**Etapa de alcance (`reach.*@paso`):**
- Se fijan 200 metas alcanzables y posturas iniciales al azar.
- El modelo ajusta los ángulos por descenso por gradiente, con los pesos congelados. PC relaja también sus latentes.
- El error es la distancia entre la punta **real** (cinemática exacta) de los ángulos obtenidos y la meta, así que un modelo directo impreciso se paga en el alcance.
- `success` es la fracción de metas con error ≤ 0.1 cm.

**Referencias:**
- `exact` hace lo mismo pero con la cinemática verdadera, como cota superior.
- `nearest` devuelve la postura del conjunto de entrenamiento cuya punta está más cerca de la meta, una búsqueda en tabla que no mejora con pasos.

**Comparabilidad entre etapas.** Las etapas no se evalúan sobre los mismos conjuntos:
- La etapa 1 evalúa en todo el espacio de trabajo.
- La etapa 2 evalúa en la región limitada (hombro −90°..90°, codo 6°..174°). Así todas las variantes se comparan sobre las mismas metas, que todas pueden alcanzar.
- La etapa 3 tiene otro brazo.

Por eso los números absolutos de etapas distintas no se comparan directamente. Dentro de una etapa sí.

## 2. Hallazgos previos (`compare_n2` y pruebas)

**Primera comparación (`compare_n2`, 3 semillas, pasos de alcance fijos).** El MLP alcanzaba 0.39 cm de mediana y PC 7.7 cm. Faltaba saber si el problema de PC era el modelo aprendido o la inferencia.

**Pesos PC + alcance por retropropagación.** Se probó tomar los pesos guardados de las redes PC de `compare_n2` y hacer el alcance como el MLP: gradiente de ½‖f(q) − meta‖² respecto de q, sin latentes.

| Alcance a 10 000 pasos (mediana) | |
|---|---|
| Pesos PC, alcance por retropropagación | 0.36–0.46 cm |
| Pesos PC, relajación PC | 6.7–8.9 cm |
| MLP | ≈ 0.39 cm |

El modelo directo de PC estaba bien; lo lento es la relajación conjunta de ángulos y latentes.

**Límites articulares, primera mirada (`compare_n2_limits`).** Con el mismo protocolo y la evaluación de entonces:

| | Libre | Limitado |
|---|---|---|
| exact: éxito | 95.7 % | 97.8 % |
| nearest: mediana | 0.88 cm | 0.63 cm |
| mlp: mediana | 0.39 cm | 0.45 cm |
| pc: mediana | 7.7 cm | 4.7 cm |

**Divergencia de las redes anchas.** En la etapa 1 (sección 3), con un paso de alcance fijo:
- Las redes PC de 128–512 neuronas divergían: la energía subía de 0.47 a 6.9 durante el alcance.
- La causa es que la curvatura de la energía respecto de q escala con ‖W₁‖², y respecto de cada latente con 1 + ‖W_{l+1}‖².
- Con un paso fijo, una red más ancha (pesos más grandes) supera el límite de estabilidad del descenso por gradiente.

`reach_normalize` divide cada paso por esa curvatura. Verificado sobre las redes de la etapa 1, con q = 1 y z = 1 normalizados:

| hidden | Normalizado | Antes |
|---|---|---|
| 32 | 0.12 cm | 0.16 cm |
| 128 | 0.26 cm | 51 cm |
| 256 | 3.1 cm | 83 cm |

La energía nunca subió. La garantía teórica es para pasos normalizados por debajo de 2 en cada variable por separado y por debajo de ≈ 1 para el sistema completo. Eso coincide con que z = 1.5 sea inestable en redes anchas (sección 4).

## 3. Etapa 1: búsqueda gruesa con 2 articulaciones (`sweep_n2`)

**Diseño:**
- 1 semilla, datos uniformes en el espacio, 50 000 de entrenamiento, 60 épocas, alcance hasta 10 000 pasos, pasos de alcance **sin normalizar**.
- PC: hidden {16, 32, 64, 128, 256, 512} × lr_x {0.01, 0.03, 0.1, 0.3} × lr_w {3e-4, 1e-3, 3e-3} × reach_lr_q {0.05, 0.2, 0.8} × reach_lr_z {0.05, 0.2, 0.8}.
- MLP: hidden × lr {3e-4, 1e-3, 3e-3} × reach_lr_q.
- 706 corridas, 92 entrenamientos, unas 1 h 50 min con 6 procesos (8.9 CPU-h).

![Etapa 1: mejor modelo directo y mejor alcance por ancho](figures/s1_ancho.png)

**Mejor configuración por ancho:**

| hidden | PC RMSE directo | PC alcance (mediana @10 000) | PC éxito | MLP RMSE directo | MLP alcance | MLP éxito |
|---|---|---|---|---|---|---|
| 16 | 0.249 | 0.27 | 9 % | 0.255 | 0.20 | 19 % |
| 32 | 0.129 | **0.16** | 30 % | 0.117 | 0.096 | 54 % |
| 64 | 0.094 | 0.22 | 22 % | 0.110 | 0.094 | 54 % |
| 128 | 0.082 | 0.98 | 4 % | 0.108 | 0.090 | 60 % |
| 256 | 0.090 | 3.5 | 0 % | 0.098 | 0.087 | 61 % |
| 512 | **0.067** | 48 | 0 % | 0.099 | **0.080** | 68 % |

Referencias: `exact` 100 % con paso 0.8; `nearest` tiene 0.96 cm de RMSE directo y 0.36 cm de mediana de alcance.

**Lo que se aprendió:**
- **El modelo directo de PC mejora con el ancho** y supera al MLP desde 64 neuronas.
- **Su alcance empeora con el ancho:** es la divergencia de la sección 2. Esto motivó `reach_normalize`.
- **lr_w bajo es mejor.** Mediana del RMSE directo sobre todos los entrenamientos PC: 0.11 cm con 3e-4, 0.16 con 1e-3, 0.30 con 3e-3.
- **lr_x importa poco en el modelo directo** (0.18–0.24 cm), salvo 0.3, que es peor.
- **Las mejores configuraciones están en el borde de la grilla** (lr bajos) **y en épocas tardías.** Hacen falta más épocas y quizás lr más bajos.
- **En el alcance de pc32 el paso de las latentes manda.** Mediana a 10 000 pasos:

  | reach_lr_q | z = 0.05 | z = 0.2 | z = 0.8 |
  |---|---|---|---|
  | 0.05 | 7.7 | 0.72 | 79 |
  | 0.2 | 6.7 | **0.28** | 88 |
  | 0.8 | 68 | 74 | 89 |

  z = 0.05 es demasiado lento; z = 0.8 diverge.

## 4. Etapa 2: confirmación con 2 articulaciones (`stage2_n2`)

**Modelos** (las mejores configuraciones de la etapa 1):

| Modelo | Arquitectura | Por qué |
|---|---|---|
| pc32 | 32 neuronas, lr_x 0.01, lr_w 1e-3 | mejor alcance PC de la etapa 1 |
| pc128 | 128 neuronas, lr_x 0.01, lr_w 3e-4 | compromiso entre modelo directo y alcance |
| pc512 | 512 neuronas, lr_x 0.1, lr_w 3e-4 | mejor modelo directo de la etapa 1 |
| mlp128, mlp512 | lr 3e-4, paso de alcance 0.8 | mejores MLP |
| exact, nearest | referencias | |

**Cambios respecto de la etapa 1:**
- 100 épocas.
- 3 semillas.
- Alcance hasta 30 000 pasos.
- PC con `reach_normalize` y pasos normalizados q ∈ {1, 1.5} × z ∈ {1, 1.5}.

**Variantes** (2 × 2):
- Datos uniformes en ángulos (`uniform`) o en el espacio (`uniform_space`).
- Brazo libre o limitado (hombro −90°..90°, codo 6°..174°).

Test, metas y posturas iniciales son siempre las mismas, dentro de la región limitada. En total 192 corridas.

### Pasos de alcance de PC

![Etapa 2: mediana del error vs pasos para cada paso normalizado](figures/s2_pasos_pc.png)

Mediana del error, promediada sobre variantes y semillas:

| Modelo | q | z | @1 000 | @10 000 | @30 000 | Éxito @30 000 |
|---|---|---|---|---|---|---|
| pc32 | 1.0 | 1.0 | 9.2 | 0.104 | 0.092 | 55 % |
| pc32 | 1.0 | 1.5 | 6.2 | 0.099 | 0.091 | 55 % |
| pc128 | 1.0 | 1.0 | 16.6 | 0.167 | 0.057 | 77 % |
| pc128 | 1.5 | 1.0 | 15.9 | 0.135 | 0.057 | 77 % |
| pc128 | · | 1.5 | 24–39 | 16–37 | 16–37 | 5–24 % (inestable) |
| pc512 | 1.0 | 1.0 | 47.8 | 11.0 | 2.21 | 6 % |
| pc512 | 1.5 | 1.0 | 47.5 | 10.8 | 2.14 | 7 % |
| pc512 | · | 1.5 | 64–65 | 63–65 | 63–65 | 0 % (inestable) |

**Lectura:**
- **El paso de los ángulos (q) casi no importa;** el de las latentes (z) sí.
- **z = 1.5 sólo funciona en la red chica.** En las anchas es inestable, lo que coincide con la cota de ≈ 1 para el sistema completo.
- **Con z = 1 todas las redes convergen, pero cuanto más ancha más lento.** pc32 llega a su piso en unos 8 000 pasos; pc128 en unos 15 000; pc512 no llega en 30 000.
- Los pasos normalizados igualan la estabilidad, no la velocidad. La relajación de una red ancha está peor condicionada: la curvatura en distintas direcciones es muy distinta y el paso lo fija la más rígida.

### Comparación de modelos

![Etapa 2: alcance de los mejores modelos, datos uniform_space, brazo limitado](figures/s2_alcance.png)

Variante `uniform_space` / limitado, PC con q = z = 1, media de 3 semillas:

| Modelo | RMSE directo | Mediana @1 000 | Mediana @30 000 | Éxito @30 000 | Entrenamiento | Alcance (200 metas) |
|---|---|---|---|---|---|---|
| mlp512 | 0.039 | 0.026 | **0.026** | **96 %** | 231 s | 81 s |
| mlp128 | 0.066 | 0.048 | 0.048 | 91 % | 59 s | 16 s |
| pc128 | 0.051 | 17 | 0.043 | 81 % | 404 s | 36 s |
| pc32 | 0.098 | 9.5 | 0.074 | 65 % | 287 s | 18 s |
| pc512 | 0.035 | 52 | 3.2 | 2 % | 2 248 s | 179 s |
| nearest | 0.47 | 0.25 | 0.25 | 12 % | — | — |
| exact | 0 | 0 | 0 | 98.5 % (100 % libre) | — | 8 s |

**Observaciones:**
- **Cuando PC converge, su error final queda cerca del error de su modelo directo,** igual que el MLP. pc128 llega a 0.043 cm con un modelo de 0.051 cm.
  - La diferencia entre PC y MLP es de velocidad, no de destino: el MLP llega a su piso en unos 500 pasos; pc128 necesita unos 15 000.
- **El MLP converge casi en el mismo número de pasos que `exact`.** El gradiente a través de la red se comporta como el de la cinemática verdadera.
- **`exact` limitado no llega al 100 %.** En cada semilla, 3–4 metas quedan trabadas a 70–100 cm, con algún ángulo en su límite. El camino de descenso desde la postura inicial choca con un límite, y el descenso proyectado no puede rodearlo: los límites crean mínimos locales.
  - Esto afecta igual a todos los modelos con gradiente, y fija su techo de éxito con límites en ≈ 98 %.
  - Se arreglaría con varias posturas iniciales, o empezando desde el centro del rango.
- **Entrenar PC cuesta 5–10× más que el MLP del mismo ancho.** Cada lote hace T = 10 pasos de inferencia.

### Datos y límites

![Etapa 2: efecto de las variantes en la mediana del error a 30 000 pasos](figures/s2_variantes.png)

Mediana del error a 30 000 pasos (cm), media de 3 semillas:

| Modelo | uniform / libre | uniform / limitado | uniform_space / libre | uniform_space / limitado |
|---|---|---|---|---|
| mlp512 | 0.050 | 0.031 | 0.038 | **0.026** |
| mlp128 | 0.052 | 0.048 | 0.069 | 0.048 |
| pc128 | 0.061 | 0.061 | 0.064 | **0.043** |
| pc32 | 0.122 | 0.086 | 0.088 | **0.074** |
| pc512 | 1.17 | 3.68 | **0.76** | 3.25 |
| nearest | 0.39 | 0.26 | 0.40 | **0.25** |

**Límites articulares:**
- Mejoran a todos los modelos salvo pc512.
- Con el codo de un solo lado cada meta tiene una única solución, y todos los datos caen en la mitad del espacio de posturas que se evalúa.
- El efecto es mayor en nearest, cuyo RMSE directo pasa de 0.99 a 0.47 cm, y en pc32. Ambos son los modelos con menos capacidad, para los que concentrar los datos más importa.

**Por qué los límites empeoran a pc512.** Es una hipótesis, sin verificar:
- La relajación de pc512 todavía no convergió a 30 000 pasos.
- El descenso proyectado (recortar q a los límites en cada paso) frena el avance cuando el camino más corto pasa por fuera de la región permitida.
- Para una red que ya avanza lento, eso pesa más.

**Datos uniformes en el espacio:**
- Ayudan con límites, en todos los modelos.
- Sin límites el efecto es mixto: mejor en mlp512, pc32 y pc512; peor en mlp128.
- La variabilidad entre semillas (líneas horizontales en la figura) es del mismo orden que muchas de estas diferencias, así que sólo las grandes son confiables.

### Curvas de aprendizaje

![Etapa 2: RMSE de validación por época y el mejor hasta el momento](figures/s2_aprendizaje.png)

**El RMSE de validación oscila hasta un orden de magnitud entre épocas consecutivas,** en PC y en MLP. Con Adam y lr constante, al final del entrenamiento los pesos saltan alrededor del mínimo.
- `keep_best` guarda la mejor época según validación (curvas sólidas). Eso funciona, pero el modelo elegido es en parte una época "con suerte".
- Esto explica buena parte de la variabilidad entre semillas.
- Un decaimiento del lr (por ejemplo coseno o escalonado) debería bajar el error final y la variabilidad, probablemente bastante.
- La mejor época está casi siempre en el último tercio: más épocas también ayudarían.

## 5. Tres articulaciones (`sweep_n3`)

**Diseño:**
- 1 semilla, articulaciones libres, 100 épocas, alcance hasta 30 000 pasos, PC con `reach_normalize` y q = 1.
- Datos `uniform` y `uniform_space`; test y metas fijos, uniformes en el espacio.
- PC: hidden {32, 128, 512} × lr_x {0.01, 0.1} × lr_w {3e-4, 1e-3} × z {0.5, 1.0}.
- MLP: hidden {128, 512} × lr {1e-4, 3e-4}.
- 60 corridas, 34 entrenamientos, 1 h 24 min con 6 procesos.

Con 3 articulaciones cada meta tiene infinitas soluciones (un ángulo libre).

![3 articulaciones: alcance de la mejor corrida de cada tipo y curvas de aprendizaje](figures/n3_alcance_aprendizaje.png)

**Mejor corrida de cada tipo** (por mediana a 30 000 pasos):

| Modelo | Configuración | RMSE directo | Mediana @1 000 | Mediana @30 000 | p90 @30 000 | Éxito @30 000 |
|---|---|---|---|---|---|---|
| mlp512 | lr 1e-4, uniform_space | **0.18** | 0.14 | **0.13** | 0.25 | **31.5 %** |
| mlp128 | lr 3e-4, uniform_space | 0.25 | 0.20 | 0.20 | 0.39 | 13 % |
| pc128 | lr_x 0.01, lr_w 3e-4, z 1, uniform | 0.25 | 40 | 0.43 | 3.0 | 4.5 % |
| pc32 | lr_x 0.01, lr_w 1e-3, z 1, uniform_space | 0.49 | 35 | 0.63 | 2.4 | 2 % |
| pc512 | lr_x 0.01, lr_w 3e-4, z 1, uniform_space | 0.31 | 51 | 1.47 | 6.5 | 2 % |
| nearest | uniform_space | 4.8 | 0.37 | 0.37 | 0.67 | 4 % |
| exact | — | 0 | 0.00006 | 0.00005 | 0.0001 | 100 % |

**Observaciones:**
- **El modelo directo es 5–10× peor que con 2 articulaciones** con los mismos datos y épocas: 0.18–0.3 cm contra 0.03–0.06. La función a aprender es más compleja, y la curva de aprendizaje sigue bajando a la época 100, con oscilaciones de 1.5–2.5× entre épocas.
- Como el alcance no puede ser mejor que el modelo directo, **con 0.18 cm de RMSE no se puede esperar mucho éxito a 0.1 cm de tolerancia.** El 31 % del MLP es lo esperable de un error de ese tamaño. La prioridad para 3 articulaciones es mejorar el modelo directo: más épocas, decaimiento del lr, quizás más datos.
- **PC sigue bajando a 30 000 pasos** (pendiente pronunciada en la figura), así que su número final todavía no es su piso. Como con 2 articulaciones, PC es tanto más lento cuanto más ancho.
- **z = 1.0 es mejor que z = 0.5 en todas las redes PC** (mediana 2.3 contra 7.6 cm). La velocidad la limita el paso de las latentes; entre 1.0 y la inestabilidad (1.5) queda poco margen.
- **Hallazgo nuevo: el lr_x de entrenamiento afecta el alcance mucho más que al modelo directo.** Mediana a 30 000 pasos sobre todas las corridas: pc32 1.0 cm con lr_x 0.01 contra 9.1 con 0.1; pc128 1.0 contra 5.8. Con el mismo RMSE directo:

  | pc128 (lr_w 3e-4, uniform_space) | RMSE directo | Alcance @30 000 |
  |---|---|---|
  | lr_x 0.01 | 0.288 | 0.48 cm |
  | lr_x 0.1 | 0.287 | 2.15 cm |

  En la etapa 1 todas las mejores redes para alcance también usaban lr_x 0.01. Hipótesis sin verificar: con lr_x chico, en entrenamiento las latentes se apartan poco de los valores de la pasada hacia adelante y PC aprende pesos parecidos a retropropagación, cuya relajación está mejor condicionada. Vale la pena probar lr_x aún menores (0.003, 0.001).
- **Datos uniformes en el espacio:** mejoran un poco, unos 6 % en la mediana del cociente `uniform_space`/`uniform`. En el alcance ganan 21 de 30 pares; en el modelo directo, 15 de 29. Es un efecto chico, comparable al ruido de una sola semilla.
- **nearest tiene 4.8 cm de error directo,** contra 0.96 con 2 articulaciones. 50 000 muestras cubren mucho peor un espacio de posturas de 3 dimensiones. Su alcance (0.37 cm) es mejor que su error directo porque hay muchas posturas distintas con la punta cerca de cada meta.

## 6. Aprender la varianza

Pregunta de los tutores: ¿usar redes PC que aprendan la varianza (precisión) de cada capa? La librería ya trae `VarPCLayer`. El análisis y las mediciones:

**El problema.** La varianza aprendida de una capa converge al error cuadrático medio de esa capa. La cinemática no tiene ruido y la red aprende muy bien, así que esos errores son minúsculos y las precisiones explotan. Medido en las redes de `compare_n2` (semilla 0, unidades normalizadas):

| Capa | ⟨ε²⟩ | Precisión implícita |
|---|---|---|
| MLP, salida | 1.3e-5 | 8 × 10⁴ |
| PC, salida | 5.7e-6 | 1.7 × 10⁵ |
| PC, capa oculta 2 | 6.0e-8 | 1.7 × 10⁷ |
| PC, capa oculta 1 | 5.1e-9 | 2.0 × 10⁸ |

**Consecuencias.**
- Precisiones de 10⁵–10⁸, distintas en 3 órdenes de magnitud entre capas, harían la relajación muchísimo más rígida. El paso estable cae en proporción, y la relajación ya es el cuello de botella.
- La varianza no codificaría ninguna incertidumbre real del problema, sólo el error residual de ajuste.

**Recomendación**, si se quiere estudiar:
1. Agregar ruido a las puntas de entrenamiento (`data.noise`, por ejemplo 0.5 cm) para que haya una varianza real que aprender.
2. Aprender sólo la varianza de la salida, con un piso.
3. Dejar las precisiones de las capas ocultas como hiperparámetros fijos.

Con 3 o más articulaciones la redundancia da otra fuente de incertidumbre (muchas posturas por meta) que sí podría ser interesante modelar. Pero eso es en la dirección inversa (meta → postura), no en el modelo directo que se aprende hoy.

## 7. Cómputo

**Máquina:** i5-11400, 6 núcleos físicos (12 hilos), unos 15 GB de RAM.

**Hilos por proceso:**
- Una red PC de 32 neuronas tarda unos 1.0 s por época, sin mejora con más hilos.
- Una de 512 neuronas pasa de 5.1 s con 1 hilo a 2.5 s con 4. Con 12 hilos es más lenta.

**Por eso `--jobs 6`:** 6 procesos de 1 hilo, con los entrenamientos agrupados por proceso. Rinde unas 5× en redes chicas y 1.7× en redes de 512.

**Duración de cada búsqueda:**

| Búsqueda | Corridas | Tiempo |
|---|---|---|
| etapa 1 | 706 | 1 h 50 min |
| etapa 2 (sin pc512) | 144 | no registrado |
| pc512 | 48 | unas 1.5 h |
| `sweep_n3` | 60 | 1 h 24 min |

**Memoria:** `nearest` con 5000 consultas × 50 000 puntos necesitaba unos 4 GB. Ahora calcula por bloques, con resultados idénticos.

## 8. Advertencias metodológicas

**Lo que limita la confianza en estos números:**
- **Una sola semilla** en la etapa 1 y en `sweep_n3`. Las diferencias menores al ~20 % no son confiables. La etapa 2 usa 3 semillas, y aun así los rangos se solapan en muchas comparaciones.
- **T = 10 son 9 pasos efectivos de inferencia antes de actualizar los pesos.** `PCTrainer` con `update_p_at="last"` actualiza los pesos en el paso T, usando las latentes después de T − 1 pasos. Es una convención de la librería, consistente en todos los experimentos (ver [informe_implementacion.md](informe_implementacion.md), sección 14).
- **Solapamiento de semillas.** El problema de alcance de la semilla s usa el generador s + 1, el mismo que los datos de la semilla s + 1. Con 3 semillas, las metas de la semilla 0 y los datos de la semilla 1 vienen del mismo flujo aleatorio. No debería sesgar nada (son sorteos con otros fines), pero no son independientes en sentido estricto.
- **Selección por validación ruidosa.** Ver la sección 4, curvas de aprendizaje.
- **No se guarda la versión del código en cada corrida,** sólo en `environment.json` de la búsqueda. Las corridas viejas de `runs/` pueden ser de versiones anteriores del código.

**Otras advertencias:**
- La meta `forward.rmse ≤ 0.01` de `compare_n2` es inalcanzable con estos modelos: el mejor es 0.026.
- Con Adam, la atenuación del gradiente de PC en las capas bajas queda enmascarada. Cociente entre el gradiente PC y el de retropropagación, hidden 32, T = 10:

  | lr_x | W₁ | W₂ | W_out |
  |---|---|---|---|
  | 0.05 | 0.06 | 0.3 | 0.8 |
  | 0.01 | 0.003 | 0.08 | 0.95 |

  Adam normaliza la magnitud y por eso igual aprende. Con SGD, PC aprendería mucho más lento en las capas bajas.

## 9. Conclusiones y próximos pasos

**Conclusiones:**
- Con 2 articulaciones, **PC aprende un modelo directo tan preciso como un MLP**, y con normalización del paso **alcanza las metas con una precisión parecida** (pc128: 0.043 cm contra 0.026–0.048 del MLP). El costo es 20–30× más pasos de inferencia y 5–10× más tiempo de entrenamiento.
- **La limitación de PC está en la dinámica de inferencia, no en lo que aprende.** Se agrava con el ancho de la red y con la dimensión del problema.
- **Restringir los ángulos ayuda y es natural para un robot.** Muestrear uniforme en el espacio ayuda poco.

**Próximos pasos sugeridos, por orden de valor esperado:**
1. **Decaimiento del lr y más épocas en el entrenamiento,** sobre todo para 3 articulaciones, donde el modelo directo (0.18–0.3 cm) es lo que limita.
2. **Explorar lr_x de entrenamiento más bajos** (0.003, 0.001), por el efecto fuerte en la velocidad del alcance (sección 5).
3. **Acelerar la relajación de PC:**
   - pasos con momento o Adam sobre las latentes;
   - normalizar por la curvatura de cada dirección (precondicionar) en vez de por la más rígida;
   - o inicializar las latentes en la pasada hacia adelante en cada paso, que es casi el alcance por retropropagación.
4. **Etapa 2 con 3 articulaciones,** con las mejores configuraciones de `sweep_n3`, 3 semillas y límites articulares.
5. **Varianza aprendida,** recién después de agregar ruido a los datos (sección 6).
6. **Mejoras menores del benchmark:**
   - flujo aleatorio propio para el alcance;
   - versión del código en cada corrida;
   - avisar de claves desconocidas en `[reach]`.
