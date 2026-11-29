# Dane wysokościowe

Tu wrzucasz pliki NMPT (Numeryczny Model Pokrycia Terenu) z Geoportalu w formacie Arc/Info ASCII Grid (`.asc`).
Pliki są w `.gitignore`, bo mają po ~100 MB.

## Skąd wziąć

1. Wejdź na https://mapy.geoportal.gov.pl
2. Na lewym pasku wybierz narzędzie „Pobierz dane z usługi WCS”.
3. Wybierz **NMPT** (układ wysokości PL-EVRF2007-NH).
4. Narysuj prostokąt (maks. 7 km²) i pobierz plik.
5. Zapisz go tutaj, np. `data/PP_srodka.asc`.

NMT (sam grunt) jest opcjonalny – jeśli go nie masz, `mapa.py` wyznaczy grunt z NMPT otwarciem morfologicznym.

## Używane mapy

| Plik | Obszar | Rozmiar |
|---|---|---|
| `PP_srodka.asc` | Kampus Piotrowo PP, Śródka, Ostrów Tumski, Malta (Poznań) | ok. 2,2 × 2,4 km, 0,5 m |
| `Poznan_glowny.asc` | Obszar ok. 2,1 km na zachód (centrum Poznania) | ok. 2,2 × 2,4 km, 0,5 m |

Współrzędne: EPSG:2180 (PL-1992). W skryptach pierwsza liczba to **wschód**, druga **północ**
(Geoportal na dolnym pasku pokazuje odwrotnie: X = północ, Y = wschód).
