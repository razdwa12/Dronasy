# Dronasy

Dron, który sam wyznacza bezpieczną trasę nad miastem i ją przelatuje.

- **Planowanie:** mapa wysokości z Geoportalu → przetwarzanie obrazu (OpenCV) → algorytm A\* → optymalna trasa 3D.
- **Sterowanie:** sieć neuronowa wytrenowana metodą RL (PPO) steruje bezpośrednio 4 silnikami drona w symulatorze fizyki PyBullet.

![Trasa A*](docs/trasa.png)

---

## Spis treści

1. [Szybki start](#szybki-start)
2. [Jak to działa](#jak-to-działa)
3. [Skala i marginesy bezpieczeństwa](#skala-i-marginesy-bezpieczeństwa)
4. [Pliki w repo](#pliki-w-repo)
5. [Instalacja](#instalacja)
6. [Wszystkie opcje](#wszystkie-opcje)
7. [Parametry](#parametry)
8. [Ograniczenia](#ograniczenia)

Ściągawka ze wszystkimi komendami: [`KOMENDY.txt`](KOMENDY.txt).

---

## Szybki start

Przy każdym nowym terminalu:

```
cd ~/Desktop/dronasy
source .venv/bin/activate
```

| Krok | Komenda | Wynik |
|---|---|---|
| 1. Trasa A\* | `python faza2_mapa_kosztu_astar.py data/PP_srodka.asc` | `trasy/trasa_<mapa>_<data>.npy` + wykres |
| 2. Trening (raz) | `python faza4_trening.py 3e6 8` | `model/best_model.zip` |
| 3. Lot z podglądem | `python faza5_lot.py --gui` | okno 3D + `trasy/lot_….png` |
| 4. Ewaluacja do raportu | `python faza7_ewaluacja.py --n 20 --przeszkody 5` | `wyniki/ewaluacja_<data>/` |

Mapy NMPT trzeba najpierw pobrać do `data/` – instrukcja w [`data/README.md`](data/README.md).

---

## Jak to działa

```
 Geoportal (NMPT .asc)
        │
        ▼
 mapa.py ─────────── wczytanie, siatka 5 m, grunt wyznaczony z NMPT
        │
        ▼
 faza2 ───────────── WIZJA (OpenCV) → mapa kosztu → A* → trasa .npy
        │                                                  │
        │      waypoint_env.py ── zadanie dla RL           │
        │            │                                     │
        │            ▼                                     │
        │      faza4 ── trening PPO → model/best_model.zip │
        │                                 │                │
        ▼                                 ▼                ▼
 faza5 / faza7 ───── dron w PyBullet leci trasą A*, sterowany przez PPO
```

**Kluczowa idea:** planowanie i sterowanie są rozdzielone. A\* zna mapę, ale nie zna fizyki. PPO zna fizykę, ale nie widzi mapy – uczy się tylko „doleć do punktu obok”. Dlatego **jeden wytrenowany model działa na każdej mapie** bez ponownego treningu.

Fazy to osobne skrypty połączone plikami (`trasy/*.npy`, `model/*.zip`), nie jeden program.

### Faza 2 – wizja i planowanie (`faza2_mapa_kosztu_astar.py`)

**1. Wczytanie mapy** (`mapa.py`). NMPT (0,5 m) jest zgrubiany do siatki 5 m: dla powierzchni max z bloku, dla gruntu min. Grunt wyznaczany jest z samego NMPT **otwarciem morfologicznym** – erozja „zjada” budynki i drzewa węższe niż 80 m, dylatacja odtwarza rzeźbę terenu:

$$\hat h_{\text{grunt}} = (h_{\text{NMPT}} \ominus B_{40\,\text{m}}) \oplus B_{40\,\text{m}}$$

**2. Mapa kosztu (wizja).** Wysokość lotu nad każdą komórką i strefy zakazane:

$$z_{\text{lot}} = \operatorname{dilate}_{10\,\text{m}}(h_{\text{NMPT}}) + D_{\min}$$

$$\text{zakaz} \iff z_{\text{lot}} - h_{\text{grunt}} > Z_{\text{AGL,max}} \;\lor\; \text{brak danych} \;\lor\; \text{strefa użytkownika}$$

Dylatacja daje margines poziomy (dron nie przeleci tuż przy krawędzi dachu), `D_MIN` – prześwit pionowy, a limit `Z_AGL_MAX` wyklucza rozwiązanie „wznieś się maksymalnie i leć prosto”.

**3. A\*.** Graf: komórki 5 × 5 m, 8 sąsiadów. Koszt krawędzi:

$$c(a \to b) = \|p_b - p_a\| + \lambda \max(0, \Delta z) + \mu \max(0, -\Delta z), \qquad \lambda = 5,\ \mu = 1$$

Wznoszenie kosztuje 5× więcej niż metr w poziomie, więc A\* woli obejść wysoki budynek niż się nad nim wspinać. Heurystyka (odległość w linii prostej) jest dopuszczalna, więc **A\* daje optimum** na tej siatce.

**4. Opcje.** Losowe punkty (`LOSUJ = 1`), strefy do ominięcia (`--omin`), losowe przeszkody – wieże 30–80 m stawiane na trasie (`--przeszkody N`).

**5. Zapis.** `trasy/trasa_<mapa>_<data>.npy` (punkty x, y, z), `…_info.npz` (profil terenu i marginesy) oraz wykres.

### Faza 4 – zadanie i trening RL (`waypoint_env.py`, `faza4_trening.py`)

**Środowisko** `WaypointAviary` (na bazie `gym-pybullet-drones`):

| Element | Wartość |
|---|---|
| Dron | Crazyflie 2.X, 27 g, 4 silniki |
| Fizyka / sterowanie | 240 Hz / 30 Hz |
| Zadanie | doleć do celu wylosowanego ±1 m od startu i tam wisieć, epizod 8 s |
| Akcja | 4 liczby $a_k \in [-1, 1]$: $\ \text{RPM}_k = \text{RPM}_{\text{hover}}(1 + 0{,}05\,a_k)$ |
| Obserwacja | **błąd pozycji względem celu** $p - p^*$, kąty, prędkości, 15 ostatnich akcji (72 liczby) |
| Koniec epizodu | 8 s albo rozbicie (> 2,5 m od celu, $z < 5$ cm, przechył > 46°) |

Nagroda:

$$r_t = e^{-2\|p_t - p^*\|} - 0{,}02\,\|\omega_t\|, \qquad r_t = -10 \ \text{przy rozbiciu}$$

Obserwacja to błąd względem celu, a nie pozycja absolutna – dlatego model nie zależy od mapy.

**Trening PPO:** 8 dronów równolegle, sieci aktor i krytyk po 2 × 128 neuronów. Co 20 tys. kroków 10 lotów testowych – najlepszy model trafia do `model/best_model.zip`.

| Etap | Co widać w TensorBoard |
|---|---|
| 0–200 tys. kroków | dron spada po chwili, nagroda ok. −7 |
| ok. 300 tys. | uczy się wisieć, `ep_len_mean` → 241 |
| ok. 500 tys. | plateau, nagroda ok. 205 z 240 |

### Faza 5 – lot po trasie (`faza5_lot.py`, `wizualizacja.py`, `metryki.py`)

**Skalowanie.** Trasa ~1 km jest pomniejszana 1:50 (`SKALA = 0.02`) do rozmiarów, w których lata Crazyflie.

**Śledzenie – „marchewka”.** Główna pętla sterowania (30 Hz):

```
co krok:
    1. p = pozycja drona
    2. znajdź najbliższy punkt trasy
    3. cel = punkt 0,6 m dalej po trasie (marchewka)
    4. akcja = model.predict([p − cel, kąty, prędkości, …])
    5. env.step(akcja)  →  8 kroków fizyki
    6. koniec, gdy dron dotarł albo spadł
```

To klasyczna pętla regulacji, w której regulatorem jest sieć neuronowa zamiast PID.

**Wynik:** błąd w skali mapy, osobno poziomy i pionowy, werdykt BEZPIECZNY / NIEBEZPIECZNY i wykres:

![Lot PPO](docs/lot.png)

### Faza 7 – ewaluacja (`faza7_ewaluacja.py`)

Fazy 2 i 5 w pętli: losuje N tras (na zmianę na obu mapach), opcjonalnie stawia przeszkody, planuje, leci bez okna i zbiera statystykę.

![Ewaluacja](docs/ewaluacja.png)

| Plik w `wyniki/ewaluacja_<data>/` | Zawartość |
|---|---|
| `podsumowanie.txt` | tabela: % sukcesów, błąd średni, max błąd poziomy, max opadnięcie, czas lotu |
| `wyniki.csv` | jeden wiersz na trasę |
| `statystyki.png` | bezpieczeństwo lotów, błąd a długość trasy, charakter tras |
| `trasy.png` | wszystkie trasy na mapach, kolor = błąd |

---

## Skala i marginesy bezpieczeństwa

**Skala.** Symulacja jest 50× mniejsza od terenu:

$$e_{\text{mapa}} = \frac{e_{\text{sym}}}{0{,}02} = 50 \cdot e_{\text{sym}}$$

Wszystkie wyniki w konsoli, na wykresach i w GUI podawane są **w skali mapy** (metry w terenie), chyba że opis mówi „w symulacji”.

**Marginesy.** Są dwa i dotyczą różnych kierunków:

| Margines | Parametr | Domyślnie | Kiedy lot jest bezpieczny |
|---|---|---|---|
| poziomy | `MARGIN × CELL` | 2 × 5 = 10 m | dron zboczył w bok mniej niż 10 m – wciąż jest nad terenem, który wliczono w wysokość lotu |
| pionowy | `D_MIN` | 10 m | dron opadł poniżej trasy mniej niż `D_MIN` – nie zahaczy o dach |

Wznoszenie się **ponad** trasę nie jest niebezpieczne, dlatego liczy się tylko opadnięcie.

Typowe wyniki (model po 4 mln kroków): błąd średni ok. 2 m, max poziomo 4–7 m, max opadnięcie 2–5 m. Przy domyślnych marginesach (10 m) loty są bezpieczne; przy `D_MIN = 3` – nie zawsze (`python faza7_ewaluacja.py --d_min 3`).

---

## Pliki w repo

| Plik | Za co odpowiada |
|---|---|
| `mapa.py` | wczytanie `.asc`, zgrubienie siatki, grunt z NMPT |
| `faza2_mapa_kosztu_astar.py` | wizja, mapa kosztu, A\*, strefy, przeszkody, zapis trasy |
| `waypoint_env.py` | środowisko RL: obserwacja, akcja, nagroda, rozbicie |
| `faza4_trening.py` | trening PPO, ewaluacja, checkpointy, wznawianie |
| `faza5_lot.py` | lot jedną trasą, metryki, wykres |
| `wizualizacja.py` | okno PyBullet: trasa, ślad, kamera, czas rzeczywisty |
| `metryki.py` | przeliczanie skali i rozbicie błędu na poziomy / pionowy |
| `faza7_ewaluacja.py` | seria losowych tras, tabela i wykresy do raportu |
| `KOMENDY.txt` | ściągawka z komendami |
| `data/` | mapy NMPT (nie w repo) |

Foldery tworzone lokalnie (nie w repo): `model/`, `logi/`, `trasy/` (pojedyncze trasy i loty), `wyniki/` (serie z fazy 7).

---

## Instalacja

Ubuntu 22.04, Python 3.12 (wymagany przez `gym-pybullet-drones`):

```
sudo add-apt-repository ppa:deadsnakes/ppa
sudo apt update
sudo apt install python3.12 python3.12-venv python3.12-dev python3.12-tk build-essential git
```

```
git clone https://github.com/razdwa12/dronasy.git
cd dronasy
python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Sprawdzenie:

```
python -c "import gym_pybullet_drones, cv2, stable_baselines3; print('ok')"
```

---

## Wszystkie opcje

### Faza 2

Ustawienia na górze pliku: `MAPA`, `LOSUJ` (0 = `START_XY`/`CEL_XY`, 1 = losowo), `LOSOWE_PRZESZKODY`, `SEED`.

```
python faza2_mapa_kosztu_astar.py data/PP_srodka.asc
python faza2_mapa_kosztu_astar.py data/Poznan_glowny.asc --przeszkody 5
python faza2_mapa_kosztu_astar.py data/PP_srodka.asc --przeszkody 5 --seed 3
python faza2_mapa_kosztu_astar.py data/PP_srodka.asc --start 360200 505600 --cel 361500 507300
python faza2_mapa_kosztu_astar.py data/PP_srodka.asc --omin 360600 506550 120
python faza2_mapa_kosztu_astar.py data/PP_srodka.asc --omin_prost 360300 506800 360500 506900
```

Współrzędne w metrach EPSG:2180: pierwsza liczba **wschód**, druga **północ** (Geoportal na dolnym pasku pokazuje odwrotnie).

### Faza 4

```
python faza4_trening.py 3e6 8
python faza4_trening.py 2e6 8 --wznow model/ostatni.zip
tensorboard --logdir logi --reload_interval 5
```

Ctrl+C zapisuje `model/ostatni.zip`. Przy wznowieniu liczba kroków to kroki **dodatkowe**.

| Plik w `model/` | Do czego |
|---|---|
| `best_model.zip` | lot (faza 5 i 7) |
| `ostatni.zip` | wznawianie treningu |
| `checkpointy/` | kopie co 100 tys. kroków |

### Faza 5

```
python faza5_lot.py --gui
python faza5_lot.py trasy/trasa_PP_srodka_20261130_143629.npy --gui
python faza5_lot.py --gui --predkosc 2
python faza5_lot.py --gui --dystans 3
python faza5_lot.py --gui --bez_kamery
python faza5_lot.py
```

Bez nazwy pliku leci najnowszą trasą. Nazwę najwygodniej dopełniać klawiszem Tab.

| Flaga | Działanie |
|---|---|
| `--gui` | okno PyBullet: zielona trasa A\*, czerwony ślad, kamera za dronem |
| `--predkosc` | tempo (1 = czas rzeczywisty) |
| `--dystans` | odległość kamery [m] |
| `--bez_kamery` | kamera nieruchoma (Ctrl + lewy przycisk = obrót, kółko = zoom) |

### Faza 7

```
python faza7_ewaluacja.py
python faza7_ewaluacja.py --n 20 --przeszkody 5
python faza7_ewaluacja.py --n 20 --przeszkody 5 --seed 1
python faza7_ewaluacja.py --d_min 3
python faza7_ewaluacja.py --n 5 --gui --predkosc 3
```

---

## Parametry

| Plik | Parametr | Domyślnie | Znaczenie |
|---|---|---|---|
| faza2, faza7 | `CELL` | 5 m | rozdzielczość siatki A\* |
| faza2, faza7 | `D_MIN` | 10 m | prześwit nad przeszkodami = margines pionowy |
| faza2, faza7 | `MARGIN` | 2 komórki | promień dylatacji = margines poziomy (10 m) |
| faza2, faza7 | `Z_AGL_MAX` | 60 m | maks. wysokość nad gruntem |
| faza2, faza7 | `LAMBDA` / `MU` | 5 / 1 | kara za wznoszenie / opadanie |
| faza4 | `n_steps`, `batch_size`, `learning_rate`, `gamma`, `net_arch` | 1024, 256, 3e-4, 0,99, [128, 128] | hiperparametry PPO |
| waypoint_env | `EPISODE_LEN_SEC` | 8 s | długość epizodu |
| faza5, faza7 | `SKALA` | 0,02 | skala mapa → symulacja (1:50) |
| faza5, faza7 | `LOOKAHEAD` | 0,6 m | odległość marchewki (mniejsza = wolniej, dokładniej) |

Przy `--wznow` model wczytuje zapisane hiperparametry PPO – zmiany w `faza4` działają tylko przy treningu od zera.

---

## Ograniczenia

- **A\* nie zna dynamiki.** Trasa ma ostre załamania (45°/90°) i skoki wysokości – tam pojawiają się szczyty błędu. Krótsza marchewka (`LOOKAHEAD`) zmniejsza błąd max kosztem dłuższego lotu.
- **Trening różni się od użycia.** Obecny model był trenowany na **nieruchomym** celu (doleć i zawiśnij), a w fazie 5 i 7 cel (marchewka) przesuwa się po trasie. *Możliwe usprawnienie, jeszcze niewdrożone:* trening z ruchomym celem.
- **Dron nie widzi przeszkód.** Bezpieczeństwo wynika z trasy i marginesów, nie z reakcji drona.
- **Dane wejściowe:** NMPT z Geoportalu w `.asc`, układ EPSG:2180.
