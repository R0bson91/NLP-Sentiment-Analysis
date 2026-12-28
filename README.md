# Sentiment analysis w domenie finansowej

**Badanie porównawcze skuteczności metod uczenia maszynowego**

Robert Kowalski, Szkoła Główna Handlowa w Warszawie, studia podyplomowe Inżynieria danych – Big Data, 2026.

[![Otwórz analizę na GitHub Pages](https://img.shields.io/badge/Otwórz_analizę-GitHub_Pages-006d71)](https://r0bson91.github.io/NLP-Sentiment-Analysis/) · [Notebook Jupyter](sentiment.ipynb) · [Wykresy i schematy](#wykresy-i-schematy)

**FinBERT uzyskał najwyższy wynik F1-Macro (0.8417)** w porównaniu trzech modeli klasyfikujących wiadomości finansowe. Badanie wykorzystuje zbiór [Twitter Financial News Sentiment](https://huggingface.co/datasets/zeroshot/twitter-financial-news-sentiment) z 9 543 tweetami treningowymi i 2 388 walidacyjnymi. Klasy to Bearish, Bullish i Neutral.

## Wyniki z pracy dyplomowej

Tabela 4.1 porównuje modele na tym samym zbiorze walidacyjnym. F1-Macro nadaje każdej klasie taką samą wagę. Klasa Neutral stanowi około 65% danych.

| Model | Precision (macro) | Recall (macro) | F-1 Score (macro) | Accuracy | Support |
| --- | --- | --- | --- | --- | --- |
| Random Forest + TF-IDF | 0.81 | 0.70 | 0.7404 | 0.82 | 2388 |
| MLP + Word2Vec | 0.45 | 0.45 | 0.4317 | 0.59 | 2388 |
| FinBERT (fine-tuned) | 0.84 | 0.84 | 0.8417 | 0.88 | 2388 |

![Rysunek 4.1. Macierze pomyłek dla trzech badanych modeli](results/rysunek-4-1.png)

W kroku 3 zwykły `Trainer` daje wynik z tabeli 4.1. W kroku 4 dodatkowy trening z ważoną funkcją straty osiąga F1-Macro 0.8363 i accuracy 0.8735. Obie macierze znajdują się w notebooku przy odpowiadających im komórkach.

## Analiza tickerów

Wariant z rozdziału 4 rozpoznaje tickery w 4 914 z 11 931 tweetów. Po rozwinięciu wielokrotnych wzmianek powstają 6 624 pary tweet–ticker. Próg 15 wzmianek spełnia 61 instrumentów. DIA ma 505 wzmianek. Najwyższy średni sentyment ma LOW (+0.597), a najniższy TJX (−0.737).

![Rysunek 4.2. Top 15 najczęściej dyskutowanych spółek i aktywów](results/rysunek-4-2.png)

Wśród 131 tweetów o Tesli dominują neutralne (72). Model przypisał 37 tweetów do klasy Bearish i 22 do Bullish. Średni sentyment wynosi −0.115.

![Rysunek 4.5. Rozkład sentymentu dla Tesli](results/rysunek-4-5.png)

## Zawartość notebooka

[Sentiment.ipynb](sentiment.ipynb) zawiera wszystkie 21 komórek kodu w kolejności z czterech źródłowych plików Colab, 13 wykresów z ich wyników, 5 rysunków, 6 schematów i 11 tabel z pracy. Opisy i przykłady towarzyszą odpowiednim etapom. Metadane każdej komórki kodu zawierają nazwę źródła, numer komórki i skrót SHA-256 jej treści.

| Źródło | Komórki | Zakres |
| --- | ---: | --- |
| `Krok_1_Random_Forest_Baseline.ipynb` | 4 | Dane, czyszczenie, TF-IDF, trening i ocena |
| `Krok_2_Word2Vec_MLP.ipynb` | 5 | Tokenizacja, embeddingi, uśrednianie, MLP i krzywa uczenia |
| `KROK_3_Armata_FinBERT.ipynb` | 2 | WordPiece, dostrajanie i walidacja FinBERT |
| `Krok_4_Dalsze_badania.ipynb` | 10 | Środowisko, trening ważony, trzy warianty analizy tickerów |

## Jak odtworzyć eksperymenty

Do odczytu wyników wystarczy [strona projektu](https://r0bson91.github.io/NLP-Sentiment-Analysis/). Wybierz „Pokaż kod” przy interesującej Cię komórce. Jeżeli podgląd dużego pliku w GitHubie zawiedzie, pobierz notebook i otwórz go w Jupyterze albo Colabie.

1. Pobierz `sentiment.ipynb` i otwórz go w nowym środowisku Google Colab. Dla FinBERT wybierz GPU. W pracy użyto Tesli T4. Zachowaj pobrany plik z wynikami i wykonuj eksperymenty na jego roboczej kopii.
2. Uruchom po kolei cztery komórki kroku 1. Pierwsza instaluje biblioteki i wczytuje TFNS. Do pobrania danych, modelu i zasobów NLTK potrzebne jest połączenie z internetem.
3. Uruchom pięć komórek kroku 2. W źródle pierwsza komórka ma zapisane przerwanie `KeyboardInterrupt`. Przy ponownym uruchomieniu poczekaj na jej zakończenie. Word2Vec i MLP wykorzystują losowość, więc kolejny trening może dać inny wynik.
4. W kroku 3 wykonaj obie komórki. Pierwsza aktualizuje pakiety. Jeśli Colab wymaga restartu, uruchom ponownie środowisko i powtórz tę komórkę przed treningiem.
5. W kroku 4 sprawdź GPU. Komórki 2 i 6 są instalacyjne. Użyj ich według potrzeb. Po zmianie wersji `transformers` zrestartuj środowisko. Komórka 7 zawiera kompletny trening i zapis checkpointów. W zapisanych analizach wykorzystano `checkpoint-1791`.
6. Wybierz wariant analizy w kroku 4. Komórka 8 daje 26 tickerów, komórka 9 daje 59, a **komórka 10 odpowiada rozdziałowi 4 i daje 61**. Warianty używają tych samych nazw plików wynikowych. Pobierz wyniki przed uruchomieniem kolejnego wariantu.

[Wymagania środowiska](requirements.txt) zestawiają wersje z logów Colaba. Do uruchomienia lokalnego przygotuj osobne środowisko Python 3.12 i zainstaluj zależności poleceniem `python -m pip install -r requirements.txt`. Otwórz plik w Jupyterze. Wbudowane polecenia `!pip` mogą zmienić wersje pakietów. Repozytorium zawiera kod i wyniki, a checkpointy powstają podczas treningu.

## Zgodność z pracą

Opis metodyki i kod zachowują różnice widoczne w materiałach źródłowych. W §3.3 pracy podano 5 000 cech TF-IDF, a w kodzie jest 10 000. Schemat 2.6 pokazuje dwie warstwy ukryte, a kod i tabela 3.2 jedną. Tabela 3.1 podaje przybliżone liczby tweetów. W §3.4 pojawia się 4 916 tweetów z tickerami, co odpowiada komórce 9. W §4.4.1 i komórce 10 jest ich 4 914.

## Wykresy i schematy

- [Schemat 2.1 (Pipeline TF-IDF)](results/schemat-2-1.png)
- [Macierz pomyłek Random Forest](results/krok-1-04-1.png)
- [Schemat 2.2 (Skip-gram architecture)](results/schemat-2-2.png)
- [Schemat 2.3 (Przestrzeń wektorowa)](results/schemat-2-3.png)
- [Schemat 2.6 (Architektura MLP + Word2Vec)](results/schemat-2-6.png)
- [Macierz pomyłek MLP i Word2Vec](results/krok-2-05-1.png)
- [Krzywa uczenia MLP](results/krok-2-05-2.png)
- [Schemat 2.4 (Architektura Transformer)](results/schemat-2-4.png)
- [Schemat 2.5 (Architektura FinBERT dla klasyfikacji sentymentu)](results/schemat-2-5.png)
- [Macierz pomyłek FinBERT z porównania modeli](results/krok-3-02-1.png)
- [Rysunek 4.1. Macierze pomyłek dla trzech badanych modeli](results/rysunek-4-1.png)
- [Macierz pomyłek FinBERT z treningu ważonego](results/krok-4-07-1.png)
- [Popularność (26 tickerów)](results/krok-4-08-1.png)
- [Polaryzacja (26 tickerów)](results/krok-4-08-2.png)
- [Mapa sentymentu (26 tickerów)](results/krok-4-08-3.png)
- [Rozkład sentymentu TSLA (26 tickerów)](results/krok-4-08-4.png)
- [Popularność (61 tickerów)](results/krok-4-10-1.png)
- [Polaryzacja (61 tickerów)](results/krok-4-10-2.png)
- [Mapa sentymentu (61 tickerów)](results/krok-4-10-3.png)
- [Rozkład sentymentu TSLA (61 tickerów)](results/krok-4-10-4.png)
- [Rysunek 4.2. Top 15 najczęściej dyskutowanych spółek/aktywów](results/rysunek-4-2.png)
- [Rysunek 4.3. Polaryzacja sentymentu – Top 10 spółek Bullish vs. Bearish](results/rysunek-4-3.png)
- [Rysunek 4.4. Mapa sentymentu rynku (sentyment vs. popularność)](results/rysunek-4-4.png)
- [Rysunek 4.5. Rozkład sentymentu dla Tesla Inc. (TSLA)](results/rysunek-4-5.png)

[Licencja MIT](LICENSE) dotyczy kodu projektu. Zbiór TFNS i model [ProsusAI/finbert](https://huggingface.co/ProsusAI/finbert) mają własne warunki użytkowania. HTML strony znajduje się w gałęzi `gh-pages`.
