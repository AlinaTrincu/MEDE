# CP4 — Structuri și anomalii în spațiul redus

**Repository:** https://github.com/AlinaTrincu/MEDE/tree/main/CP4_U7_Q7_1  
**Date:** CP2, lac × lună, 5.000 de observații held-out din 2018–noiembrie 2021. UMAP-urile CP3 au fost antrenate pe 2001–2017 și reutilizate aici pentru a păstra separarea temporală.

## Ce rulează analiza

` scripts/cp4_structure_analysis.py ` compară trei reprezentări:

- **JRC:** baseline univariată `log1p(water_km2)`, standardizată folosind numai perioada de antrenare; JRC are o singură variabilă numerică, deci nu se aplică reducere dimensională.
- **ERA5-Land:** embedding UMAP 2D din `t2m_c` și `precip_mm`.
- **Combinat:** embedding UMAP 2D din aria apei, temperatură, precipitații și doi termeni calendaristici `month_sin/cos`.

Pe fiecare vedere se testează K-Means pentru k=2…6. Silhouette este calculat pe un eșantion fix de până la 2.000 observații. Stabilitatea este media ARI dintre etichetele K-Means de referință și predicțiile după 30 bootstrap-uri (cu înlocuire) per seed UMAP. Raportez deviația standard în bootstrap-uri și, separat, variația între seed-uri UMAP. Seed-urile UMAP sunt 11, 23, 37, 51 și 79. Isolation Forest marchează candidați outlier cu contaminare setată la 1%; scorurile și primele 20 observații per vedere sunt exportate.

## Rezultatul principal

Maximul silhouette pentru vederea combinată este la k=6 (media 0,499; SD între seed-uri 0,030), cu ARI bootstrap 0,890 ± 0,106 (deviația standard între resample-uri; variația mediei între seed-uri este 0,105). k=3 este aproape la silhouette (0,454; SD între seed-uri 0,015), dar mai stabil (ARI 0,989; SD bootstrap 0,011). ERA5-Land selectează k=3 (silhouette 0,456; ARI bootstrap 0,972 ± 0,048). Partiția combinată diferă de cea ERA5-Land (ARI 0,197) și de baseline-ul JRC (ARI 0,001), indicând o segmentare adăugată de vederea combinată. Silhouette-ul JRC este calculat în 1D și nu este direct comparabil cu silhouette-urile UMAP 2D.

Combinatul conține și sezonalitatea (`month_sin/cos`), deci diferența nu poate fi atribuită exclusiv fuziunii surselor meteo cu JRC. Rezultatul este exploratoriu pe perioada temporală de test (2018–XI 2021): lacurile apar și în antrenare, deci aceasta nu este o validare pe lacuri complet nevăzute. Outlierii sunt candidați pentru verificare.

## Rulare

Din rădăcina repository-ului, după instalarea dependențelor CP3 (`numpy`, `pandas`, `scikit-learn`):

```bash
python CP4_U7_Q7_1/scripts/cp4_structure_analysis.py
```

Opțional, pentru o rulare rapidă de verificare:

```bash
python CP4_U7_Q7_1/scripts/cp4_structure_analysis.py --bootstraps 2
```

Scriptul citește datele CP2 și embedding-urile CP3 și scrie CSV-urile în `CP4_U7_Q7_1/results/cp4/`.

## Rezultate

- `cp4_view_comparison.csv` — tabel comparativ pentru slide.
- `cp4_k_sweep.csv` — ablația k=2…6 și stabilitate pe fiecare vedere.
- `cp4_cluster_profiles.csv` — profile descriptive ale clusterelor.
- `cp4_test_assignments.csv` — cluster și marcaj outlier per observație held-out.
- `cp4_top_outliers.csv` — primii 20 candidați outlier per vedere.
