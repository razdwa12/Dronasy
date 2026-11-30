# Dronasy

Planowanie optymalnej trasy drona na podstawie mapy wysokościowej z Geoportalu (system wizyjny + A\*) i sterowanie lotem nauczone metodą RL (PPO) w symulatorze **gym-pybullet-drones** (Gymnasium + PyBullet).

![Trasa A* ze strefami do ominięcia](docs/trasa_strefy.png)

## Jak to działa

```
NMPT z Geoportalu (.asc)
        │
        ▼
[mapa.py]  wczytanie, zgrubienie do siatki 5 m, grunt z NMPT (otwarcie morfologiczne)
        │
        ▼
[faza2]   system wizyjny (OpenCV) → mapa kosztu → A* → trasa_<mapa>.npy
        │
        ▼
[faza5]   dron w PyBullet śledzi trasę, sterowany polityką PPO z [faza4]
```

Planowanie i sterowanie są rozdzielone:

| Warstwa | Metoda | Zależy od mapy? |
|---|---|---|
| Planowanie trasy | Wizja (OpenCV) + A\* | Tak – liczona od zera dla każdej mapy i każdej pary punktów |
| Sterowanie lotem | PPO (stable-baselines3), akcja = obroty 4 silników | **Nie** – polityka uczy się „leć do punktu przed sobą”, więc jeden model działa na każdej mapie |

### Model planowania (faza 2)

Wysokość obiektów i przeszkody:

$$h_{\text{obj}} = h_{\text{NMPT}} - h_{\text{NMT}}, \qquad \hat h_{\text{NMT}} = (h_{\text{NMPT}} \ominus B_{40\,\text{m}}) \oplus B_{40\,\text{m}}$$

Wysokość lotu (margines bezpieczeństwa przez dylatację):

$$z_{\text{lot}} = \operatorname{dilate}(h_{\text{NMPT}}) + d_{\min}$$

Koszt krawędzi A\* (siatka 5 m, 8 sąsiadów):

$$c(a \to b) = \|p_b - p_a\| + \lambda \max(0, \Delta z) + \mu \max(0, -\Delta z)$$

Komórki zakazane: brak danych, $z_{\text{lot}} - h_{\text{NMT}} > z_{\text{AGL,max}}$ oraz strefy podane przez użytkownika.
To wyklucza rozwiązanie „wznieś się maksymalnie i leć prosto”.

### Model sterowania (faza 4)

Dron Crazyflie 2.X, fizyka PyBullet 240 Hz, sterowanie 30 Hz. Obserwacja: błąd pozycji względem celu, kąty, prędkości liniowe i kątowe. Nagroda:

$$r_t = e^{-2\|p_t - p^*\|} - 0{,}02\,\|\omega_t\|, \qquad r_t = -10 \text{ przy rozbiciu}$$

W trakcie treningu cel jest losowany w otoczeniu ±1 m. W fazie 5 trasa A\* jest skalowana 1:50, a dron goni punkt 0,6 m przed sobą na trasie.

## Struktura repo

| Plik | Za co odpowiada |
|---|---|
| `mapa.py` | Wczytanie `.asc`, zgrubienie siatki, wyznaczenie gruntu z NMPT gdy brak NMT |
| `faza2_mapa_kosztu_astar.py` | System wizyjny (OpenCV: dylatacja, detekcja obiektów), mapa kosztu, A\*, strefy do ominięcia, zapis `trasa_<mapa>.npy` i wykresu |
| `waypoint_env.py` | Własne środowisko `WaypointAviary` (Gymnasium) na bazie `gym-pybullet-drones`: obserwacja, nagroda, warunki rozbicia |
| `faza4_trening.py` | Trening PPO: równoległe środowiska, ewaluacja, checkpointy, zapis przy Ctrl+C, wznawianie |
| `wizualizacja.py` | Podgląd lotu w oknie PyBullet: trasa A* (zielona), ślad drona (czerwony), START/CEL, kamera śledząca drona, tempo w czasie rzeczywistym |
| `faza7_ewaluacja.py` | Ewaluacja na serii losowych tras (obie mapy, opcjonalnie przeszkody): tabela CSV, podsumowanie i wykresy do raportu |
| `faza5_lot.py` | Lot wytrenowanego drona po trasie A\*, statystyki błędu, wykresy, podgląd 3D (`--gui`) |
| `data/` | Mapy NMPT z Geoportalu (nie są w repo – instrukcja w `data/README.md`) |
| `docs/` | Przykładowe wyniki |

## Instalacja (Ubuntu 22.04)

`gym-pybullet-drones` wymaga Pythona 3.12.

```
sudo add-apt-repository ppa:deadsnakes/ppa
sudo apt update
sudo apt install python3.12 python3.12-venv python3.12-dev python3.12-tk build-essential git
```

```
git clone https://github.com/razdwa12/Dronasy.git
cd Dronasy
python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Instalacja kompiluje PyBullet, więc potrwa kilka minut. Sprawdzenie:

```
python -c "import gym_pybullet_drones, cv2, stable_baselines3; print('ok')"
```

Przy każdym nowym terminalu:

```
cd Dronasy
source .venv/bin/activate
```

## Szybki start

Wszystko uruchamiasz z głównego folderu repo z włączonym venv:

```
cd Dronasy
source .venv/bin/activate
```

**Trasy A\* dla obu map:**

```
python faza2_mapa_kosztu_astar.py data/PP_srodka.asc
python faza2_mapa_kosztu_astar.py data/Poznan_glowny.asc
```

**To samo z 5 losowymi przeszkodami:**

```
python faza2_mapa_kosztu_astar.py data/PP_srodka.asc --przeszkody 5
python faza2_mapa_kosztu_astar.py data/Poznan_glowny.asc --przeszkody 5
```

Każde uruchomienie wypisze na końcu, gdzie zapisało trasę, np. `zapisano: trasy/trasa_PP_srodka_20261129_154624.npy`.

**Wizualizacja lotu – najnowsza trasa:**

```
python faza5_lot.py --gui
```

**Wizualizacja lotu – konkretna trasa.** Najpierw zobacz, jakie trasy masz:

```
ls trasy/trasa_*.npy
```

Potem podaj wybraną nazwę (daty w nazwach będą u Ciebie inne):

```
python faza5_lot.py trasy/trasa_PP_srodka_20261129_154624.npy --gui
python faza5_lot.py trasy/trasa_Poznan_glowny_20261129_154635.npy --gui
```

Nazwy nie trzeba przepisywać: wpisz `python faza5_lot.py trasy/trasa_PP` i naciśnij **Tab** – terminal dopełni resztę (dwa razy Tab pokaże listę, jeśli pasuje kilka plików).

| Flaga | Co robi |
|---|---|
| `--gui` | Okno PyBullet: zielona trasa A*, czerwony ślad drona, kamera za dronem, czas rzeczywisty |
| `--predkosc 2` | Tempo odtwarzania (1 = czas rzeczywisty, 2 = dwa razy szybciej, 0.5 = zwolnione) |
| `--dystans 3` | Odległość kamery od drona [m] (domyślnie 1.5) |
| `--bez_kamery` | Kamera stoi w miejscu – można ją obracać myszą (Ctrl + lewy przycisk) i przybliżać kółkiem |
| bez `--gui` | Bez okna, szybciej – tylko wyniki w konsoli i wykres `trasy/lot_….png` |

Po zakończeniu lotu okno zostaje otwarte – zamykasz je klawiszem Enter w terminalu.

Lot jest bezpieczny, gdy `blad w skali mapy ... max` jest mniejszy niż ok. 10 m (margines `D_MIN` + dylatacja).

## Uruchomienie (szczegóły)

Najpierw pobierz mapę do `data/` (patrz `data/README.md`).

### 1. Trasa A\* (dla każdej mapy)

Ustawienia na górze `faza2_mapa_kosztu_astar.py`:

```python
MAPA = "data/PP_srodka.asc"
LOSUJ = 0                     # 0 = START_XY/CEL_XY, 1 = losowe punkty
START_XY = (360617, 506096)   # wschód, północ [m, EPSG:2180]
CEL_XY = (360460, 507046)
MIN_ODLEGLOSC = 500.0         # min. odległość przy losowaniu
```

```
python faza2_mapa_kosztu_astar.py
```

Albo z terminala (flagi mają pierwszeństwo nad ustawieniami w pliku):

```
python faza2_mapa_kosztu_astar.py data/Poznan_glowny.asc
python faza2_mapa_kosztu_astar.py data/PP_srodka.asc --start 360617 506096 --cel 360460 507046
```

Strefy do ominięcia (opcjonalne, można podawać wielokrotnie):

```
python faza2_mapa_kosztu_astar.py data/PP_srodka.asc --omin 360600 506550 120 --omin_prost 360300 506800 360500 506900
```

- `--omin X Y R` – koło o środku (X, Y) i promieniu R metrów
- `--omin_prost X1 Y1 X2 Y2` – prostokąt

Losowe przeszkody (np. wieże/dźwigi o wysokości 30–80 m i promieniu 10–40 m):

```
python faza2_mapa_kosztu_astar.py data/PP_srodka.asc --przeszkody 5
python faza2_mapa_kosztu_astar.py data/PP_srodka.asc --przeszkody 5 --seed 3
```

Ustawienia na górze pliku: `LOSOWE_PRZESZKODY` (liczba), `NA_TRASIE` (1 = stawiane na trasie wyznaczonej bez przeszkód, 0 = gdziekolwiek na mapie), `PRZESZKODA_R`, `PRZESZKODA_H`, `SEED` (ten sam seed = te same przeszkody).
Przeszkody podnoszą powierzchnię terenu, więc A\* sam decyduje, czy je obejść, czy przelecieć nad nimi (jeśli zmieszczą się w limicie `Z_AGL_MAX`).

Wynik: `trasy/trasa_<mapa>_<data>_<godzina>.npy` i `.png` – każda trasa osobno, nic się nie nadpisuje.

### 2. Trening PPO (raz)

```
python faza4_trening.py 3e6 8
```

Argumenty: liczba kroków, liczba równoległych środowisk. 3 mln kroków to około godziny na laptopie.
Ctrl+C w dowolnym momencie zapisuje `model/ostatni.zip`.

Podgląd treningu w drugim terminalu:

```
tensorboard --logdir logi
```

Wznowienie treningu (liczba = dodatkowe kroki):

```
python faza4_trening.py 2e6 8 --wznow model/ostatni.zip
```

| Plik w `model/` | Kiedy | Do czego |
|---|---|---|
| `best_model.zip` | Najlepsza ewaluacja (10 lotów) | Lot w fazie 5 |
| `ostatni.zip` | Koniec treningu lub Ctrl+C | Wznawianie |
| `checkpointy/` | Co 100 tys. kroków | Kopie zapasowe |
| `best.txt` | Razem z `best_model` | Żeby wznowienie nie nadpisało lepszego modelu |

### 3. Lot (dla każdej trasy)

Bez podania pliku leci **najnowszą** trasą z `trasy/`:

```
python faza5_lot.py --gui
```

Konkretna trasa:

```
python faza5_lot.py trasy/trasa_PP_srodka_20261129_154049.npy --gui
```

Wynik: błąd średni i maksymalny (w symulacji i w skali mapy) oraz `trasy/lot_<mapa>_<data>_<godzina>.npy` i `.png` obok trasy.

![Lot PPO po trasie A*](docs/lot_ppo.png)

### 4. Ewaluacja na wielu trasach (faza 7)

Losuje trasy naprzemiennie na obu mapach (start i cel 500–1200 m od siebie), planuje A\*, leci bez okna i zbiera wyniki:

```
python faza7_ewaluacja.py
python faza7_ewaluacja.py --n 20 --przeszkody 5
python faza7_ewaluacja.py --n 20 --przeszkody 5 --seed 1
python faza7_ewaluacja.py --n 5 --gui --predkosc 3
```

`--gui` pokazuje każdy lot w oknie PyBullet (domyślnie 3× szybciej niż w rzeczywistości).

Wynik w `wyniki/ewaluacja_<data>_<godzina>/`:

| Plik | Zawartość |
|---|---|
| `podsumowanie.txt` | Tabela per mapa i razem: % sukcesów, błąd średni/max, wydłużenie trasy, czas lotu |
| `wyniki.csv` | Jeden wiersz na trasę (start, cel, długość, koszt J z przeszkodami i bez, błędy, sukces) |
| `statystyki.png` | Histogram błędu max, błąd a długość trasy, charakter tras |
| `trasy.png` | Wszystkie trasy na mapach, kolor = błąd max |
| `trasa_XX.npy`, `lot_XX.npy` | Dane każdej trasy i lotu |

Sukces = dron dotarł do celu, nie rozbił się i max błąd < `D_MIN` (10 m).

## Parametry

| Plik | Parametr | Domyślnie | Znaczenie |
|---|---|---|---|
| `faza2` | `CELL` | 5 m | Rozdzielczość siatki A\* |
| `faza2` | `D_MIN` | 10 m | Minimalny prześwit nad przeszkodami |
| `faza2` | `Z_AGL_MAX` | 60 m | Maks. wysokość nad gruntem |
| `faza2` | `MARGIN` | 2 komórki | Promień dylatacji (margines bezpieczeństwa) |
| `faza2` | `LAMBDA` / `MU` | 5 / 1 | Kara za wznoszenie / opadanie |
| `faza4` | `n_steps`, `batch_size`, `learning_rate`, `gamma`, `net_arch` | 1024, 256, 3e-4, 0,99, [128,128] | Hiperparametry PPO |
| `waypoint_env` | `EPISODE_LEN_SEC` | 8 s | Długość epizodu |
| `waypoint_env` | zakres celu w `reset()` | ±1 m (xy), ±0,5 m (z) | Skąd losowane są cele w treningu |
| `faza5` | `SKALA` | 0,02 | Skala mapa → symulacja (1:50) |
| `faza5` | `LOOKAHEAD` | 0,6 m | Odległość „marchewki” na trasie |

Uwaga: przy `--wznow` model wczytuje swoje zapisane hiperparametry PPO – zmiany w `faza4` działają przy treningu od zera. Zmiany w `waypoint_env.py` działają od razu.

## Ograniczenia

- A\* daje optimum kosztu $J$ na siatce 5 m, ale nie uwzględnia dynamiki (prędkości, przyspieszeń, promienia skrętu) – tę część przejmuje PPO.
- Dron nie widzi przeszkód; bezpieczeństwo wynika z trasy i marginesu $d_{\min}$ + dylatacja. Lot jest bezpieczny, gdy maksymalny błąd śledzenia (w skali mapy) jest mniejszy od tego marginesu.
- Dane wejściowe: NMPT z Geoportalu w `.asc`, układ EPSG:2180.
