# NoSQL HW2 — Семантичний пошук по науковим статтям arXiv

Побудова повного пайплайну семантичного пошуку: від сирих текстів до працюючого пошукового рушія з використанням Pinecone, specter2 ембеддингів, chunking-стратегій та гібридного BM25+vector пошуку через RRF.

## Структура проєкту

```
.
├── .env
├── .gitignore
├── requirements.txt
├── data/
│   └── arxiv_subset.parquet
├── embeddings/
│   └── embeddings.npy
├── scripts/
│   ├── 01_prepare_data.py
│   ├── 02_embed.py
│   ├── 03_load_to_pinecone.py
│   ├── 04_search.py
│   ├── 05_chunking.py
│   └── 06_hybrid_search.py
└── README.md
```

## Налаштування оточення

```bash
pip install -r requirements.txt
```

Створіть файл `.env` у корені проєкту:
```
PINECONE_API_KEY=your-api-key-here
```

Завантажте датасет:
```bash
kaggle datasets download -d Cornell-University/arxiv
unzip arxiv.zip
```

---

## Частина 1 - Підготовка даних і вибір інструментів

### 1.1. Завантаження і підготовка датасету

#### Вивід скрипту `01_prepare_data.py`

```
Reading dataset: 10000it [00:00, 121814.48it/s]

Loaded articles: 10000

Category distribution (top-10):
category
astro-ph              1838
hep-th                 680
hep-ph                 671
quant-ph               564
gr-qc                  350
cond-mat.mes-hall      307
cond-mat.str-el        292
cond-mat.mtrl-sci      291
cond-mat.stat-mech     271
math.AG                209
Name: count, dtype: int64

Year distribution:
year
2007    10000
Name: count, dtype: int64

Sample record:
{'id': '0704.0001', 'title': 'Calculation of prompt diphoton production cross sections at Tevatron and\n  LHC energies', 'abstract': 'A fully differential calculation in perturbative quantum chromodynamics is\npresented for the production of massive photon pairs at hadron colliders. All\nnext-to-leading order perturbative contributions from quark-antiquark,\ngluon-(anti)quark, and gluon-gluon subprocesses are included, as well as\nall-orders resummation of initial-state gluon radiation valid at\nnext-to-next-to-leading logarithmic accuracy. The region of phase space is\nspecified in which the calculation is most reliable. Good agreement is\ndemonstrated with data from the Fermilab Tevatron, and predictions are made for\nmore detailed tests with CDF and DO data. Predictions are shown for\ndistributions of diphoton pairs produced at the energy of the Large Hadron\nCollider (LHC). Distributions of the diphoton pairs from the decay of a Higgs\nboson are contrasted with those produced from QCD processes at the LHC, showing\nthat enhanced sensitivity to the signal can be obtained with judicious\nselection of events.', 'authors': 'Balázs C., Berger E. L., Nadolsky P. M., Yuan C. -P.', 'year': 2007, 'category': 'hep-ph'}

Saved to data/arxiv_subset.parquet
```

### 1.2. Вибір інструментів

#### 1.2.1. Порівняння Pinecone, Qdrant та Chroma

**Pinecone** - це повністю керована хмарна векторна база даних (managed SaaS). Вона не потребує самостійного розгортання інфраструктури: користувач працює через API, а Pinecone автоматично масштабує ресурси. Ліцензія - пропрієтарна (закритий код), є безкоштовний Starter-тір з обмеженнями (до 5 індексів, до 2 ГБ сховища). Основна перевага - простота використання і висока продуктивність на великих обсягах даних завдяки оптимізованій серверній інфраструктурі. Найкраще підходить для продакшн-сценаріїв, коли команда не хоче адмініструвати інфраструктуру і потрібен швидкий старт.

**Qdrant** - це open-source векторна БД (ліцензія Apache 2.0), написана на Rust. Може розгортатися як self-hosted (Docker, Kubernetes) або через Qdrant Cloud (managed). Має високу продуктивність завдяки HNSW-індексу та написанню на Rust, підтримує розширену фільтрацію та payload-індекси. Ідеальний вибір, коли потрібен повний контроль над інфраструктурою, робота з чутливими даними (on-premise) або коли бюджет обмежений.

**Chroma** - це легка open-source бібліотека (ліцензія Apache 2.0), орієнтована на швидкий прототипінг та інтеграцію з LLM-фреймворками (LangChain, LlamaIndex). Може працювати in-memory або з локальним сховищем (SQLite + DuckDB). Продуктивність на великих обсягах значно нижча, ніж у Pinecone/Qdrant. Найкращий вибір для прототипів, навчальних проєктів та локальної розробки, де не потрібна масштабованість.

#### 1.2.2. Чому specter2_base, а не all-MiniLM-L6-v2?

Модель `allenai/specter2_base` - це спеціалізована модель для роботи з науковими текстами, розроблена Allen Institute for AI. Згідно з [карткою моделі на HuggingFace](https://huggingface.co/allenai/specter2_base), SPECTER2 навчена на великому корпусі наукових публікацій і оптимізована для задач: пошук релевантних статей, класифікація наукових текстів та кластеризація.

На відміну від неї, `all-MiniLM-L6-v2` - це універсальна модель загального призначення, навчена на різноманітних текстах. Хоча вона працює швидше і дає менші вектори, вона не має спеціалізації на науковій термінології та структурі академічних текстів. Для задачі пошуку по arXiv-статтях specter2 дає значно кращу якість ранжування, оскільки розуміє контекст наукового дискурсу - методології, результати, цитування.

#### 1.2.3. Вибір метрики схожості

У картці моделі на HuggingFace немає прямої рекомендації щодо метрики схожості. Разом з тим в документі [SciRepEval: A Multi-Format Benchmark for Scientific Document
Representations](https://arxiv.org/pdf/2211.13308v2) згадується про те, що ембеддинги в задачах retrieval зазвичай порівнюють через кутову близькість; у практичній реалізації sentence-transformers ми використовуємо нормалізовані вектори, тому cosine similarity та dot product дають еквівалентне ранжування. Коректний вибір метрики є важливим при створенні індексу в Pinecone, адже він напряму впливає на порядок результатів. Якщо обрати метрику, неузгоджену з тим, як ви формуєте й порівнюєте ембеддинги, якість видачі може погіршитися.

У нашому випадку ми використовуємо `dotproduct` як метрику індексу, що є еквівалентним cosine similarity для нормалізованих векторів (дивись пояснення в підрозділі 1.3).

### 1.3. Отримання ембеддингів

#### 1.3.1. Вивід скрипту `02_embed.py`

```
Loaded 10000 records from data/arxiv_subset.parquet
Loading model: allenai/specter2_base
No sentence-transformers model found with name allenai/specter2_base. Creating a new one with mean pooling.
config.json: 100%|█████████████████████████████████████████████████████████████████████████████████████████| 754/754 [00:00<00:00, 2.04MB/s]
pytorch_model.bin: 100%|█████████████████████████████████████████████████████████████████████████████████| 440M/440M [00:38<00:00, 11.3MB/s]
tokenizer_config.json: 100%|███████████████████████████████████████████████████████████████████████████████| 453/453 [00:00<00:00, 2.50MB/s]
vocab.txt: 228kB [00:00, 8.26MB/s]
tokenizer.json: 717kB [00:00, 31.8MB/s]
special_tokens_map.json: 100%|██████████████████████████████████████████████████████████████████████████████| 125/125 [00:00<00:00, 388kB/s]
Encoding 10000 texts (batch_size=64)...                                                                           | 0.00/125 [00:00<?, ?B/s]
model.safetensors: 100%|█████████████████████████████████████████████████████████████████████████████████| 440M/440M [00:37<00:00, 11.7MB/s]
Batches: 100%|████████████████████████████████████████████████████████████████████████████████████████████| 157/157 [03:01<00:00,  1.16s/it]
Batches: 100%|████████████████████████████████████████████████████████████████████████████████████████████| 157/157 [03:01<00:00,  4.28it/s]
Total texts encoded: 10000
Embedding dimension: 768
Norm of first embedding: 1.000000

Embeddings saved to embeddings/embeddings.npy
```

#### 1.3.2. Чому cosine similarity еквівалентна dot product для нормалізованих ембеддингів?

Косинусна схожість визначається як:

$$\cos(\mathbf{a}, \mathbf{b}) = \frac{\mathbf{a} \cdot \mathbf{b}}{||\mathbf{a}|| \cdot ||\mathbf{b}||}$$

Якщо обидва вектори нормалізовані (мають одиничну довжину), тобто $||\mathbf{a}|| = 1$ і $||\mathbf{b}|| = 1$, то знаменник дорівнює $1 \cdot 1 = 1$, і формула спрощується до:

$$\cos(\mathbf{a}, \mathbf{b}) = \mathbf{a} \cdot \mathbf{b}$$

Тобто косинусна схожість стає рівною скалярному добутку. Це дозволяє використовувати більш ефективний dot product замість cosine, що потребує додаткового обчислення норм.

---

## Частина 2 - Завантаження даних і метадані

### 2.1. Вивід скрипту `03_load_to_pinecone.py`

```
Creating index 'arxiv-papers'...
Index is ready.
Loaded 10000 records and 10000 embeddings
Uploading to Pinecone: 100%|█████████████████████████████████████████████████| 50/50 [00:57<00:00,  1.14s/it]

Total vectors upserted: 10000
Index stats — total vectors: 10000
```

---

## Частина 3 - Пошукові запити

### 3.1. Вивід скрипту `04_search.py`

```
No sentence-transformers model found with name allenai/specter2_base. Creating a new one with mean pooling.

>>> QUERY: teaching machines to recognize objects in pictures

================================================================================
  Pure Semantic Search
================================================================================

  [1] Score: 0.8288
      Title: Capturing knots in polymers
      Category: cond-mat.soft | Year: 2007.0
      Abstract: This paper visualizes a knot reduction algorithm...

  [2] Score: 0.8263
      Title: Symbolic sensors : one solution to the numerical-symbolic interface
      Category: physics.ins-det | Year: 2007.0
      Abstract: This paper introduces the concept of symbolic sensor as an extension of the
smart sensor one. Then, the links between the physical world and the symbolic
one are introduced. The creation of symbols is...

  [3] Score: 0.8256
      Title: The Mathematics
      Category: math.HO | Year: 2007.0
      Abstract: This is an essay that considering the knowledge structure and language of a
different nature, attempts to build on an explanation of the object of study
and characteristics of the mathematical science...

  [4] Score: 0.8170
      Title: Modeling the field of laser welding melt pool by RBFNN
      Category: physics.comp-ph | Year: 2007.0
      Abstract: Efficient control of a laser welding process requires the reliable prediction
of process behavior. A statistical method of field modeling, based on
normalized RBFNN, can be successfully used to predic...

  [5] Score: 0.8146
      Title: Why should anyone care about computing with anyons?
      Category: quant-ph | Year: 2007.0
      Abstract: In this article we present a pedagogical introduction of the main ideas and
recent advances in the area of topological quantum computation. We give an
overview of the concept of anyons and their exoti...

>>> QUERY: reinforcement learning (filter: year >= 2021, category = cs.LG)

================================================================================
  Filtered Search A: cs.LG, year >= 2021
================================================================================

>>> QUERY: reinforcement learning (filter: year < 2015)

================================================================================
  Filtered Search B: year < 2015
================================================================================

  [1] Score: 0.8445
      Title: Multi-Agent Modeling Using Intelligent Agents in the Game of Lerpa
      Category: cs.MA | Year: 2007.0
      Abstract: Game theory has many limitations implicit in its application. By utilizing
multiagent modeling, it is possible to solve a number of problems that are
unsolvable using traditional game theory. In this ...

  [2] Score: 0.8194
      Title: Introduction to Phase Transitions in Random Optimization Problems
      Category: cond-mat.stat-mech | Year: 2007.0
      Abstract: Notes of the lectures delivered in Les Houches during the Summer School on
Complex Systems (July 2006)....

  [3] Score: 0.8102
      Title: Architecture for Pseudo Acausal Evolvable Embedded Systems
      Category: cs.NE | Year: 2007.0
      Abstract: Advances in semiconductor technology are contributing to the increasing
complexity in the design of embedded systems. Architectures with novel
techniques such as evolvable nature and autonomous behavi...

  [4] Score: 0.8010
      Title: Why only few are so successful ?
      Category: physics.pop-ph | Year: 2007.0
      Abstract: In many professons employees are rewarded according to their relative
performance. Corresponding economy can be modeled by taking $N$ independent
agents who gain from the market with a rate which depe...

  [5] Score: 0.7993
      Title: Opinion Dynamics and Sociophysics
      Category: physics.soc-ph | Year: 2007.0
      Abstract: No abstract given. Contents:
  I. Definition and Introduction
  II. Schelling Model
  III. Opinion Dynamics
  IV. Languages, Hierarchies and Football
  V. Future Directions...

>>> Comparison of filtered results:
Filter A (recent cs.LG) returns papers focused on modern RL techniques,
while Filter B (pre-2015) returns foundational and early RL work.
The semantic relevance is similar, but the context and methods differ significantly.

================================================================================
  Local Metric Comparison
================================================================================

  Query: "teaching machines to recognize objects in pictures"

  --- Cosine Similarity (top-5) ---
  [1] Score: 0.8294 | Capturing knots in polymers
  [2] Score: 0.8260 | Symbolic sensors : one solution to the numerical-symbolic interface
  [3] Score: 0.8254 | The Mathematics
  [4] Score: 0.8181 | Modeling the field of laser welding melt pool by RBFNN
  [5] Score: 0.8142 | Python for Education: Computational Methods for Nonlinear Systems

  --- Dot Product (top-5) ---
  [1] Score: 0.8294 | Capturing knots in polymers
  [2] Score: 0.8260 | Symbolic sensors : one solution to the numerical-symbolic interface
  [3] Score: 0.8254 | The Mathematics
  [4] Score: 0.8181 | Modeling the field of laser welding melt pool by RBFNN
  [5] Score: 0.8142 | Python for Education: Computational Methods for Nonlinear Systems

  --- L2 Distance (top-5, lower is better) ---
  [1] Distance: 0.5842 | Capturing knots in polymers
  [2] Distance: 0.5899 | Symbolic sensors : one solution to the numerical-symbolic interface
  [3] Distance: 0.5910 | The Mathematics
  [4] Distance: 0.6032 | Modeling the field of laser welding melt pool by RBFNN
  [5] Distance: 0.6095 | Python for Education: Computational Methods for Nonlinear Systems

  --- Summary ---
  Cosine top-5 indices: [378, 3350, 4115, 610, 3181]
  Dot product top-5 indices: [378, 3350, 4115, 610, 3181]
  L2 top-5 indices: [378, 3350, 4115, 610, 3181]

  Cosine == Dot Product: True
  Cosine == L2: True
  For normalized embeddings, cosine and dot product are mathematically identical.
  L2 distance is monotonically related to cosine: L2^2 = 2 - 2*cos(a,b),
  so rankings should also match for normalized vectors.
```

### 3.2. Порівняння фільтрованих результатів

Фільтр A (`year >= 2021, category = cs.LG`) повернув порожній результат. Це очікувано: наш датасет містить лише 10 000 перших записів з arXiv, і всі вони датуються 2007 роком (що видно з виводу скрипту `01_prepare_data.py`). Відповідно, жодна стаття не задовольняє умову `year >= 2021`.

Фільтр B (`year < 2015`) повернув 5 результатів, оскільки всі статті в індексі мають рік 2007, що задовольняє цю умову. Результати семантично релевантні запиту "reinforcement learning" - серед них статті про multi-agent моделювання, оптимізаційні задачі та еволюційні системи.

Це демонструє важливий практичний аспект фільтрації: навіть якщо семантично релевантні документи існують, жорсткі фільтри за метаданими можуть повністю відсікти видачу. У реальному продакшн-сценарії з повним датасетом arXiv (мільйони статей за 1991–2024 рр.) обидва фільтри повертали б результати.

### 3.3. Чи збігаються топ-5 для cosine і dot product і чому?

Так, топ-5 для cosine similarity і dot product повністю збігаються. Це математично закономірно: оскільки всі ембеддинги нормалізовані (мають одиничну довжину), cosine similarity вироджується у dot product (як показано у формулі з Частини 1). Обидві метрики дають ідентичні скори та ідентичне ранжування.

### 3.4. Чи відрізняються результати для L2 і чому?

Для нормалізованих ембеддингів L2-відстань і cosine similarity пов'язані монотонною залежністю:

$$||\mathbf{a} - \mathbf{b}||^2 = ||\mathbf{a}||^2 + ||\mathbf{b}||^2 - 2(\mathbf{a} \cdot \mathbf{b}) = 2 - 2\cos(\mathbf{a}, \mathbf{b})$$

Оскільки ця залежність монотонна (менший L2 - більший cosine), ранжування для L2 має збігатися з ранжуванням для cosine і dot product. Різниця лише в тому, що для L2 кращі документи мають менші значення (відстані), а для cosine - більші (схожості).

### 3.5. Що сталося б, якби ембеддинги не були нормалізовані?

Якби ембеддинги не були нормалізовані, результати cosine similarity та dot product відрізнялися б. Dot product враховує не лише кут між векторами (напрямок), а й їх довжини (магнітуди). Документи з більшими за нормою ембеддингами отримували б вищі скори за dot product, навіть якщо вони семантично менш релевантні. L2-відстань також давала б інші результати, оскільки вона чутлива до абсолютних значень компонент вектора. Тому нормалізація є критичною для забезпечення коректного порівняння семантичної схожості.

---

## Частина 4 - Chunking

### 4.1. Вивід скрипту `05_chunking.py`

```
No sentence-transformers model found with name allenai/specter2_base. Creating a new one with mean pooling.
Selected 30 papers with longest abstracts
Abstract length range: 1835 - 1872 chars

Preparing chunks...
  Fixed-size: 236 chunks from 30 papers
  Semantic: 236 chunks from 30 papers

================================================================================
  FIXED-SIZE CHUNKING
================================================================================
  Creating index 'arxiv-chunks-fixed'...
  Encoding 236 chunks...
Batches: 100%|█████████████████████████████████████████████████████████████████████████████████████████████████████████| 4/4 [00:01<00:00,  2.36it/s]
  Uploading Fixed-size: 100%|██████████████████████████████████████████████████████████████████████████████████████████| 2/2 [00:04<00:00,  2.12s/it]
  Index 'arxiv-chunks-fixed' — total vectors: 236

================================================================================
  Search Results — Fixed-size Chunking
================================================================================

  Query: "teaching machines to recognize objects in pictures"
    [1] Score: 0.7948
        Title: NBODY meets stellar population - The HYDE-PARC Project
        Chunk #2.0: regions in the object. Since stars are evolving in mass the stellar evolution may also influence the dynamics of the system. Hence, if one is interest...
    [2] Score: 0.7839
        Title: The Kinematics of the Ultra-Faint Milky Way Satellites: Solving the
  Missing Satellite Problem
        Chunk #7.0: of Milky Way satellite galaxies. [slightly abridged]...
    [3] Score: 0.7823
        Title: NBODY meets stellar population - The HYDE-PARC Project
        Chunk #0.0: N-body simulations give us a rough idea of how the shape of a simulated object appears in three-dimensional space. From an observational point of view...
    [4] Score: 0.7822
        Title: Ages for illustrative field stars using gyrochronology: viability,
  limitations and errors
        Chunk #1.0: sequence stars using only their rotation periods and colors. The technique is clarified and developed here, and used to derive ages for illustrative g...
    [5] Score: 0.7778
        Title: Spin Effects in Quantum Chromodynamics and Recurrence Lattices with
  Multi-Site Exchanges
        Chunk #1.0: of recursive (hierarchical) lattices. We apply the method of dynamical mapping (or recursive lattices) for investigation of magnetic properties of the...

  Query: "reinforcement learning for game playing"
    [1] Score: 0.7619
        Title: Spin Effects in Quantum Chromodynamics and Recurrence Lattices with
  Multi-Site Exchanges
        Chunk #1.0: of recursive (hierarchical) lattices. We apply the method of dynamical mapping (or recursive lattices) for investigation of magnetic properties of the...
    [2] Score: 0.7605
        Title: Spin Effects in Quantum Chromodynamics and Recurrence Lattices with
  Multi-Site Exchanges
        Chunk #0.0: In this thesis, we consider some spin effects in QCD and recurrence lattices with multi-site exchanges. Main topic of our manuscript are critical phen...
    [3] Score: 0.7560
        Title: NBODY meets stellar population - The HYDE-PARC Project
        Chunk #2.0: regions in the object. Since stars are evolving in mass the stellar evolution may also influence the dynamics of the system. Hence, if one is interest...
    [4] Score: 0.7487
        Title: UV Star Formation Rates in the Local Universe
        Chunk #7.0: smaller total error than previous measurements (abridged)....
    [5] Score: 0.7478
        Title: NBODY meets stellar population - The HYDE-PARC Project
        Chunk #5.0: such as the PEGASE code. For clusters in a tidal field we found that the integrated colors become relatively bluer due to energy equipartition effects...

  Query: "natural language understanding and text generation"
    [1] Score: 0.7318
        Title: NBODY meets stellar population - The HYDE-PARC Project
        Chunk #2.0: regions in the object. Since stars are evolving in mass the stellar evolution may also influence the dynamics of the system. Hence, if one is interest...
    [2] Score: 0.7288
        Title: Spin Effects in Quantum Chromodynamics and Recurrence Lattices with
  Multi-Site Exchanges
        Chunk #0.0: In this thesis, we consider some spin effects in QCD and recurrence lattices with multi-site exchanges. Main topic of our manuscript are critical phen...
    [3] Score: 0.7280
        Title: Spin Effects in Quantum Chromodynamics and Recurrence Lattices with
  Multi-Site Exchanges
        Chunk #1.0: of recursive (hierarchical) lattices. We apply the method of dynamical mapping (or recursive lattices) for investigation of magnetic properties of the...
    [4] Score: 0.7097
        Title: UV Star Formation Rates in the Local Universe
        Chunk #5.0: hosting a strong AGN appear to represent the massive continuation of this sequence. Weak AGN, while also massive, have lower SFR, sometimes extending ...
    [5] Score: 0.7290
        Title: UV Star Formation Rates in the Local Universe
        Chunk #7.0: smaller total error than previous measurements (abridged)....

================================================================================
  SEMANTIC CHUNKING
================================================================================
  Creating index 'arxiv-chunks-semantic'...
  Encoding 236 chunks...
Batches: 100%|█████████████████████████████████████████████████████████████████████████████████████████████████████████| 4/4 [00:01<00:00,  2.35it/s]
  Uploading Semantic: 100%|████████████████████████████████████████████████████████████████████████████████████████████| 2/2 [00:02<00:00,  1.42s/it]
  Index 'arxiv-chunks-semantic' — total vectors: 236

================================================================================
  Search Results — Semantic Chunking
================================================================================

  Query: "teaching machines to recognize objects in pictures"
    [1] Score: 0.7879
        Title: NBODY meets stellar population - The HYDE-PARC Project
        Chunk #0.0: N-body simulations give us a rough idea of how the shape of a simulated
object appears in three-dimensional space. From an observational point of view...
    [2] Score: 0.7822
        Title: NBODY meets stellar population - The HYDE-PARC Project
        Chunk #3.0: Hence, if
one is interested in simulating what the morphology will look like through a
telescope, one needs to simulate in addition evolving stars and...
    [3] Score: 0.7792
        Title: Ages for illustrative field stars using gyrochronology: viability,
  limitations and errors
        Chunk #3.0: We delineate which stars it cannot
currently be used on. We then calibrate the age dependence using the Sun. The
errors are propagated to understand t...
    [4] Score: 0.7789
        Title: Ages for illustrative field stars using gyrochronology: viability,
  limitations and errors
        Chunk #1.0: The technique is
clarified and developed here, and used to derive ages for illustrative groups
of nearby, late-type field stars with measured rotation...
    [5] Score: 0.7773
        Title: NBODY meets stellar population - The HYDE-PARC Project
        Chunk #1.0: The faint stars may be the most common
stars in the system but the morphological information obtained by observations
of an object may be dominated by...

  Query: "reinforcement learning for game playing"
    [1] Score: 0.7583
        Title: NBODY meets stellar population - The HYDE-PARC Project
        Chunk #3.0: Hence, if
one is interested in simulating what the morphology will look like through a
telescope, one needs to simulate in addition evolving stars and...
    [2] Score: 0.7579
        Title: Spin Effects in Quantum Chromodynamics and Recurrence Lattices with
  Multi-Site Exchanges
        Chunk #0.0: In this thesis, we consider some spin effects in QCD and recurrence lattices
with multi-site exchanges. Main topic of our manuscript are critical phen...
    [3] Score: 0.7578
        Title: NBODY meets stellar population - The HYDE-PARC Project
        Chunk #2.0: Due
to dynamical effects, such as energy equipartition, different masses of stars
may populate different regions in the object. Since stars are evolvi...
    [4] Score: 0.7570
        Title: Spin Effects in Quantum Chromodynamics and Recurrence Lattices with
  Multi-Site Exchanges
        Chunk #1.0: We apply the method of
dynamical mapping (or recursive lattices) for investigation of magnetic
properties of the fluid and solid $^3$He, phase transit...
    [5] Score: 0.7508
        Title: Spin Effects in Quantum Chromodynamics and Recurrence Lattices with
  Multi-Site Exchanges
        Chunk #2.0: First, we analyze the helix-coil phase transition for
polypeptides and proteins, and describe an quasi unfolding transition (like the
cold denaturatio...

  Query: "natural language understanding and text generation"
    [1] Score: 0.7327
        Title: NBODY meets stellar population - The HYDE-PARC Project
        Chunk #3.0: Hence, if
one is interested in simulating what the morphology will look like through a
telescope, one needs to simulate in addition evolving stars and...
    [2] Score: 0.7264
        Title: Spin Effects in Quantum Chromodynamics and Recurrence Lattices with
  Multi-Site Exchanges
        Chunk #0.0: In this thesis, we consider some spin effects in QCD and recurrence lattices
with multi-site exchanges. Main topic of our manuscript are critical phen...
    [3] Score: 0.7198
        Title: NBODY meets stellar population - The HYDE-PARC Project
        Chunk #2.0: Due
to dynamical effects, such as energy equipartition, different masses of stars
may populate different regions in the object. Since stars are evolvi...
    [4] Score: 0.7183
        Title: A model for the Globular Cluster extreme anomalies
        Chunk #0.0: In spite of the efforts made in the latest years, still there is no
comprehensive explanation for the chemical anomalies of globular cluster stars....
    [5] Score: 0.7174
        Title: Ages for illustrative field stars using gyrochronology: viability,
  limitations and errors
        Chunk #3.0: We delineate which stars it cannot
currently be used on. We then calibrate the age dependence using the Sun. The
errors are propagated to understand t...

Done. Chunk indexes 'arxiv-chunks-fixed' and 'arxiv-chunks-semantic' are available in Pinecone Console.
```

### 4.2. Яка стратегія дає більш осмислені чанки?

За результатами експерименту, обидві стратегії показали порівнянну якість пошуку - різниця в скорах не перевищує 0.01. Fixed-size chunking навіть отримав вищий top-1 скор у 2 з 3 запитів (0.7948 vs 0.7879, 0.7619 vs 0.7583), тоді як semantic chunking трохи кращий лише в одному (0.7327 vs 0.7318). Обидві стратегії згенерували однакову кількість чанків (236).

Теоретично semantic chunking має перевагу, оскільки зберігає цілісність речень і логічних одиниць тексту. Однак на практиці ця різниця нівелюється тим, що: (1) наш датасет містить лише наукові абстракти (короткі, структуровані тексти), де навіть фрагменти речень залишаються семантично зв'язними; (2) модель specter2 навчена на наукових текстах і добре "розуміє" навіть неповні фрагменти; (3) overlap у 10 слів у fixed-size частково компенсує розрізання речень.

### 4.3. Чи є випадки розрізаних речень і як це впливає на ембеддинги?

Так, при fixed-size chunking речення часто розрізаються посередині, особливо якщо розмір чанка малий (50 слів). Це негативно впливає на якість ембеддингів: модель отримує на вхід неповну думку, що призводить до менш точного семантичного представлення. Ембеддинг незавершеного речення "представляє" інший зміст, ніж повне речення. Semantic chunking уникає цієї проблеми, оскільки використовує межі речень як точки розбиття.

### 4.4. Як розмір overlap впливає на кількість чанків і покриття тексту?

Більший overlap (перекриття) збільшує загальну кількість чанків, оскільки кожен наступний чанк починається ближче до попереднього. Це забезпечує краще покриття тексту - кожна частина оригінального тексту потрапляє у більше чанків, що знижує ризик "втрати" важливого фрагмента. Однак збільшення overlap має ціну: більше чанків означає більше ембеддингів для обчислення і зберігання, а також потенційне дублювання результатів при пошуку. Оптимальний overlap зазвичай становить 10-20% від розміру чанка.

---

## Частина 5 - Гібридний пошук

### 5.1. Вивід скрипту `06_hybrid_search.py`

```
No sentence-transformers model found with name allenai/specter2_base. Creating a new one with mean pooling.
Building BM25 index...
BM25 index built over 10000 documents

================================================================================
  QUERY: "BERT fine-tuning"
================================================================================

  --- BM25 ---
  Query: "BERT fine-tuning"
    [1] Score: 11.5017 | The NMSSM Solution to the Fine-Tuning Problem, Precision Electroweak
  Constrain
         Category: hep-ph | Year: 2007
    [2] Score: 9.5047 | Fine-Tuning in Brane-antibrane Inflation
         Category: hep-th | Year: 2007
    [3] Score: 8.0545 | Conformal dynamics in gauge theories via non-perturbative
  renormalization grou
         Category: hep-ph | Year: 2007
    [4] Score: 7.3391 | Inverse Monte-Carlo determination of effective lattice models for SU(3)
  Yang-M
         Category: hep-lat | Year: 2007
    [5] Score: 6.9883 | Eternal Inflation is "Expensive"
         Category: hep-th | Year: 2007

  --- Vector (Pinecone) ---
  Query: "BERT fine-tuning"
    [1] Score: 0.8645 | Misere quotients for impartial games: Supplementary material
         Category: math.CO | Year: 2007
    [2] Score: 0.8533 | Introduction to Phase Transitions in Random Optimization Problems
         Category: cond-mat.stat-mech | Year: 2007
    [3] Score: 0.8500 | Abstract Convexity and Cone-Vexing Abstractions
         Category: math.FA | Year: 2007
    [4] Score: 0.8481 | The Compositions of the Differential Operations and Gateaux Directional
  Deriva
         Category: math.CO | Year: 2007
    [5] Score: 0.8473 | Experimental local realism tests without fair sampling assumption
         Category: quant-ph | Year: 2007

  --- Hybrid (RRF, k=60) ---
  Query: "BERT fine-tuning"
    [1] Score: 0.0164 | The NMSSM Solution to the Fine-Tuning Problem, Precision Electroweak
  Constrain
         Category: hep-ph | Year: 2007
    [2] Score: 0.0164 | Misere quotients for impartial games: Supplementary material
         Category: math.CO | Year: 2007
    [3] Score: 0.0161 | Fine-Tuning in Brane-antibrane Inflation
         Category: hep-th | Year: 2007
    [4] Score: 0.0161 | Introduction to Phase Transitions in Random Optimization Problems
         Category: cond-mat.stat-mech | Year: 2007
    [5] Score: 0.0159 | Conformal dynamics in gauge theories via non-perturbative
  renormalization grou
         Category: hep-ph | Year: 2007

  All hybrid top-5 documents appear in at least one individual method's top-5.

================================================================================
  QUERY: "Yann LeCun convolutional networks"
================================================================================

  --- BM25 ---
  Query: "Yann LeCun convolutional networks"
    [1] Score: 13.4827 | On Punctured Pragmatic Space-Time Codes in Block Fading Channel
         Category: cs.IT | Year: 2007
    [2] Score: 13.3659 | Trellis-Coded Quantization Based on Maximum-Hamming-Distance Binary
  Codes
         Category: cs.IT | Year: 2007
    [3] Score: 8.2349 | Response of degree-correlated scale-free networks to stimuli
         Category: cond-mat.dis-nn | Year: 2007
    [4] Score: 7.6366 | Numerical evaluation of the upper critical dimension of percolation in
  scale-f
         Category: cond-mat.dis-nn | Year: 2007
    [5] Score: 7.5805 | On Automorphism Groups of Networks
         Category: physics.soc-ph | Year: 2007

  --- Vector (Pinecone) ---
  Query: "Yann LeCun convolutional networks"
    [1] Score: 0.8479 | Multilayer Perceptron with Functional Inputs: an Inverse Regression
  Approach
         Category: math.ST | Year: 2007
    [2] Score: 0.8431 | The Netsukuku network topology
         Category: cs.NI | Year: 2007
    [3] Score: 0.8429 | The Compositions of the Differential Operations and Gateaux Directional
  Deriva
         Category: math.CO | Year: 2007
    [4] Score: 0.8346 | Modeling the field of laser welding melt pool by RBFNN
         Category: physics.comp-ph | Year: 2007
    [5] Score: 0.8314 | Adaptive classification of temporal signals in fixed-weights recurrent
  neural 
         Category: math.OC | Year: 2007

  --- Hybrid (RRF, k=60) ---
  Query: "Yann LeCun convolutional networks"
    [1] Score: 0.0303 | Optimization in Gradient Networks
         Category: cond-mat.stat-mech | Year: 2007
    [2] Score: 0.0164 | On Punctured Pragmatic Space-Time Codes in Block Fading Channel
         Category: cs.IT | Year: 2007
    [3] Score: 0.0164 | Multilayer Perceptron with Functional Inputs: an Inverse Regression
  Approach
         Category: math.ST | Year: 2007
    [4] Score: 0.0161 | Trellis-Coded Quantization Based on Maximum-Hamming-Distance Binary
  Codes
         Category: cs.IT | Year: 2007
    [5] Score: 0.0161 | The Netsukuku network topology
         Category: cs.NI | Year: 2007

  Documents unique to hybrid (not in individual top-5): {1143}

================================================================================
  QUERY: "making computers understand human emotions from text"
================================================================================

  --- BM25 ---
  Query: "making computers understand human emotions from text"
    [1] Score: 18.2706 | An Automated Evaluation Metric for Chinese Text Entry
         Category: cs.HC | Year: 2007
    [2] Score: 17.1435 | On the Development of Text Input Method - Lessons Learned
         Category: cs.CL | Year: 2007
    [3] Score: 16.6411 | Towards Understanding the Origin of Genetic Languages
         Category: q-bio.GN | Year: 2007
    [4] Score: 12.0869 | Detecting anchoring in financial markets
         Category: q-fin.TR | Year: 2007
    [5] Score: 11.8141 | Database Manipulation on Quantum Computers
         Category: quant-ph | Year: 2007

  --- Vector (Pinecone) ---
  Query: "making computers understand human emotions from text"
    [1] Score: 0.8287 | Opinion Dynamics and Sociophysics
         Category: physics.soc-ph | Year: 2007
    [2] Score: 0.8228 | On the Development of Text Input Method - Lessons Learned
         Category: cs.CL | Year: 2007
    [3] Score: 0.8092 | Extracting the hierarchical organization of complex systems
         Category: physics.soc-ph | Year: 2007
    [4] Score: 0.8028 | Novelty and Collective Attention
         Category: cs.CY | Year: 2007
    [5] Score: 0.8021 | Narratives within immersive technologies
         Category: cs.HC | Year: 2007

  --- Hybrid (RRF, k=60) ---
  Query: "making computers understand human emotions from text"
    [1] Score: 0.0323 | On the Development of Text Input Method - Lessons Learned
         Category: cs.CL | Year: 2007
    [2] Score: 0.0164 | An Automated Evaluation Metric for Chinese Text Entry
         Category: cs.HC | Year: 2007
    [3] Score: 0.0164 | Opinion Dynamics and Sociophysics
         Category: physics.soc-ph | Year: 2007
    [4] Score: 0.0159 | Towards Understanding the Origin of Genetic Languages
         Category: q-bio.GN | Year: 2007
    [5] Score: 0.0159 | Extracting the hierarchical organization of complex systems
         Category: physics.soc-ph | Year: 2007

  All hybrid top-5 documents appear in at least one individual method's top-5.

================================================================================
  RRF Parameter Sensitivity: k=1 vs k=60
================================================================================

  Query: "BERT fine-tuning"

  RRF with k=1 (aggressive — top-ranked items dominate):
    [1] RRF Score: 0.500000 | The NMSSM Solution to the Fine-Tuning Problem, Precision Electroweak
 
    [2] RRF Score: 0.500000 | Misere quotients for impartial games: Supplementary material
    [3] RRF Score: 0.333333 | Fine-Tuning in Brane-antibrane Inflation
    [4] RRF Score: 0.333333 | Introduction to Phase Transitions in Random Optimization Problems
    [5] RRF Score: 0.250000 | Conformal dynamics in gauge theories via non-perturbative
  renormaliz

  RRF with k=60 (smooth — more even weight distribution):
    [1] RRF Score: 0.016393 | The NMSSM Solution to the Fine-Tuning Problem, Precision Electroweak
 
    [2] RRF Score: 0.016393 | Misere quotients for impartial games: Supplementary material
    [3] RRF Score: 0.016129 | Fine-Tuning in Brane-antibrane Inflation
    [4] RRF Score: 0.016129 | Introduction to Phase Transitions in Random Optimization Problems
    [5] RRF Score: 0.015873 | Conformal dynamics in gauge theories via non-perturbative
  renormaliz

  k=1 top-5 indices:  [8389, 6406, 6984, 2535, 3658]
  k=60 top-5 indices: [8389, 6406, 6984, 2535, 3658]
  Same ranking: True
```

### 5.2. Порівняльна таблиця методів пошуку

| Запит | BM25 Top-1 | Vector Top-1 | Hybrid (RRF) Top-1 |
|---|---|---|---|
| "BERT fine-tuning" | The NMSSM Solution to the Fine-Tuning Problem (11.50) | Misere quotients for impartial games (0.86) | The NMSSM Solution to the Fine-Tuning Problem (0.0164) |
| "Yann LeCun convolutional networks" | On Punctured Pragmatic Space-Time Codes (13.48) | Multilayer Perceptron with Functional Inputs (0.85) | **Optimization in Gradient Networks** (0.0303) |
| "making computers understand human emotions from text" | An Automated Evaluation Metric for Chinese Text Entry (18.27) | Opinion Dynamics and Sociophysics (0.83) | On the Development of Text Input Method (0.0323) |

### 5.3. Який метод дав кращий результат і чому?

Жоден метод не знайшов по-справжньому релевантних документів, оскільки всі запити стосуються ML/NLP (BERT, convolutional networks, sentiment analysis), а в датасеті лише статті з 2007 року - переважно з фізики та математики. Проте різниця між методами наочна:

- **BM25** знаходить статті за збігом окремих слів: "fine-tuning" - статті про fine-tuning у фізиці (NMSSM, Brane-antibrane Inflation); "networks" - статті про мережі (scale-free networks, network topology); "text" + "understand" + "computers" - статті про text input та quantum computers. Результати лексично релевантні, але семантично - ні.
- **Vector** знаходить тематично ближчі статті: для запиту "Yann LeCun convolutional networks" - статті про neural networks (Multilayer Perceptron, RBFNN); для "human emotions from text" - статті про opinion dynamics та social computing. Семантичний пошук краще розуміє загальну тему.
- **Hybrid (RRF)** комбінує обидва підходи. Найцікавіший результат - для запиту "making computers understand human emotions from text": стаття "On the Development of Text Input Method" була на 2-му місці в обох методах, і RRF підняв її на 1-ше місце (score 0.0323 - найвищий RRF-скор), оскільки стабільна присутність у верхній частині обох списків отримує більшу вагу.

### 5.4. Чи є документи в топ-5 гібридного пошуку, яких немає в топ-5 окремих методів?

Так. Для запиту "Yann LeCun convolutional networks" гібридний пошук вивів на 1-ше місце статтю **"Optimization in Gradient Networks"** (doc #1143, RRF score 0.0303), якої **немає** в топ-5 ні BM25, ні vector пошуку. Це означає, що вона була, наприклад, на 6-10 позиції в обох списках, і RRF агрегував ці ранги, піднявши її вище за документи, які були першими лише в одному методі.

Для двох інших запитів ("BERT fine-tuning" та "making computers understand human emotions from text") всі документи з гібридного топ-5 присутні хоча б в одному з окремих методів. Це типова поведінка RRF: унікальні документи з'являються, коли обидва методи погоджуються щодо релевантності документа, який окремо не потрапляє на верхні позиції.

### 5.5. Як зміна параметра k в RRF впливає на видачу?

Параметр $k$ у формулі RRF ($\text{score} = \sum \frac{1}{k + \text{rank}}$) контролює згладжування різниці між рангами. При маленькому $k$ (наприклад, $k=1$) різниця між першим і другим рангом значна ($1/2$ проти $1/3$), що надає надмірну вагу документам на першій позиції. При великому $k$ (наприклад, $k=60$) різниця мінімальна ($1/61$ проти $1/62$), що розподіляє вагу рівномірніше.

У нашому експерименті **ранжування для k=1 і k=60 виявилося ідентичним** (Same ranking: True). Це пояснюється тим, що для запиту "BERT fine-tuning" BM25 і vector методи дають чітко різні топ-5 без пограничних документів, які б змагалися за одні й ті ж позиції. Зміна $k$ впливає лише на абсолютні значення скорів (0.5 vs 0.0164 для top-1), але не на відносний порядок. Різниця між k=1 і k=60 стає помітною, коли є документи з близькими агрегованими рангами з обох методів - тоді $k$ визначає, чи перемагає документ з однією сильною позицією чи документ зі стабільно середніми позиціями в обох списках.

---

## Частина 6 - Аналіз і висновки

### 6.1. Семантичний пошук vs BM25

Експеримент показав чітку різницю між методами:

- **BM25** знаходить документи за лексичним збігом токенів. Запит "BERT fine-tuning" повернув статті зі словом "fine-tuning" в назві ("Тhe NMSSM Solution to the Fine-Tuning Problem", "Fine-Tuning in Brane-antibrane Inflation") - точний лексичний збіг, але семантично нерелевантні документи (фізика, не ML). Аналогічно, "Yann LeCun convolutional networks" повернув статті зі словом "networks" (про мережі в фізиці, не про neural networks).
- **Векторний пошук** краще "розуміє" тему: для "Yann LeCun convolutional networks" знайшов статті про neural networks ("Multilayer Perceptron", "RBFNN", "recurrent neural"), а для "human emotions from text" - про social dynamics ("Opinion Dynamics and Sociophysics"). Хоча результати все одно не ідеальні (в датасеті немає ML-статей), векторний пошук обирає тематично ближчі документи.
- **Гібридний (RRF)** комбінує обидва підходи. Найяскравіший приклад: для "making computers understand human emotions from text" RRF підняв "On the Development of Text Input Method" на 1-ше місце (була 2-ю в обох методах), а для "Yann LeCun convolutional networks" вивів на 1-ше місце статтю "Optimization in Gradient Networks", якої не було в топ-5 жодного окремого методу.

### 6.2. Вплив розміру чанка

У нашому експерименті з чанками по 50 слів (overlap 10) fixed-size і semantic стратегії дали однакову кількість чанків (236) і порівнянну якість пошуку (різниця top-1 скорів < 0.01). Це пояснюється специфікою датасету: наукові абстракти — це короткі, структуровані тексти, де навіть фрагменти речень залишаються семантично зв'язними.

Теоретично, якщо чанк занадто маленький (10–15 слів), ембеддинг буде шумним - модель не зможе вловити основну ідею. Якщо занадто великий (500+ слів), він змішує кілька тем, і ембеддинг стає розмитим. Оптимальний розмір залежить від задачі: для наукових анотацій - 50–100 слів, для книг чи звітів - 200–300 слів з перекриттям.

### 6.3. Невідповідна метрика: L2 з нормалізованими векторами

Якби ми створили індекс з метрикою L2 (euclidean) для нормалізованих ембеддингів, пошук все одно працював би коректно, але з іншою інтерпретацією скорів. Математичне обґрунтування:

Для одиничних векторів ($||\mathbf{a}|| = ||\mathbf{b}|| = 1$):

$$||\mathbf{a} - \mathbf{b}||^2 = ||\mathbf{a}||^2 - 2\mathbf{a}\cdot\mathbf{b} + ||\mathbf{b}||^2 = 1 - 2\mathbf{a}\cdot\mathbf{b} + 1 = 2(1 - \cos(\mathbf{a}, \mathbf{b}))$$

Отже:

$$L2 = \sqrt{2(1 - \cos(\mathbf{a}, \mathbf{b}))}$$

Це монотонне перетворення cosine similarity, тому **ранжування збережеться** - той самий порядок документів, лише інші числові значення скорів. Проте Pinecone оптимізує внутрішні алгоритми під обрану метрику, тому використання правильної метрики (dotproduct або cosine) з нормалізованими ембеддингами є більш ефективним з точки зору швидкості пошуку.

### 6.4. Обмеження Pinecone Starter

Основні обмеження безкоштовного тіру Pinecone Starter:
- **До 5 індексів** одночасно - достатньо для нашого завдання (основний + два чанк-індекси).
- **До 2 ГБ сховища** - достатньо для 10 000 статей, але недостатньо для великих корпусів.
- **Обмежені регіони** - лише aws/us-east-1.
- **100 namespace'ів на індекс** - обмежує мультитенантні сценарії.
- **Немає backups та replicas** - дані можуть бути втрачені.

Для масштабування до 10 мільйонів статей потрібно:
1. Перейти на платний тір Pinecone (або self-hosted Qdrant/Milvus) для підтримки великої кількості векторів.
2. Використовувати шардинг і розбиття індексу на namespace'и за категоріями або роками.
3. Оптимізувати ембеддинги: знизити розмірність (PCA/матрична факторизація) або використати квантизацію (binary/scalar quantization).
4. Батчева індексація з паралелізмом та retry-логікою.
5. Можливо, перейти на модель з меншою розмірністю (наприклад, 256-d) для економії пам'яті та прискорення пошуку.
