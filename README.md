# Sentiment analysis w domenie finansowej

**Badanie porównawcze skuteczności metod uczenia maszynowego**

Robert Kowalski · SGH · Inżynieria danych – Big Data · 2026

[Pełna analiza z wykresami](https://r0bson91.github.io/NLP-Sentiment-Analysis/) · [Notebook Jupyter](sentiment.ipynb) · [Wykresy PNG](results/)

Projekt porównuje klasyfikację wiadomości finansowych jako Bearish, Bullish i Neutral. Wykorzystuje [Twitter Financial News Sentiment](https://huggingface.co/datasets/zeroshot/twitter-financial-news-sentiment) z 9 543 tweetami treningowymi i 2 388 walidacyjnymi. Główną miarą jest F1-Macro, która nadaje każdej klasie jednakową wagę.

## Porównanie modeli

W zbiorze walidacyjnym znalazło się 347 wiadomości Bearish, 475 Bullish i 1 566 Neutral. W każdej macierzy pomyłek wiersze odpowiadają rzeczywistym klasom, a kolumny predykcjom.

| Model | F1-Macro | Accuracy |
| --- | ---: | ---: |
| Random Forest + TF-IDF | 0.7404 | 0.82 |
| MLP + Word2Vec | 0.4317 | 0.59 |
| FinBERT | 0.8417 | 0.88 |

| Model | F1 Bearish | F1 Bullish | F1 Neutral |
| --- | ---: | ---: | ---: |
| Random Forest + TF-IDF | 0.63 | 0.71 | 0.89 |
| MLP + Word2Vec | 0.16 | 0.40 | 0.74 |
| FinBERT | 0.79 | 0.82 | 0.92 |

### Random Forest i TF-IDF

Model wykorzystuje 100 drzew oraz do 10 000 cech z unigramów i bigramów. Poprawnie rozpoznał 1 479 z 1 566 wiadomości neutralnych. Do klasy Neutral przypisał także 141 wiadomości Bearish i 156 Bullish.

![Macierz pomyłek Random Forest i TF-IDF](results/krok-1-04-1.png)

### MLP i Word2Vec

Każdy tweet reprezentuje średnia 100-wymiarowych wektorów słów. Sieć z 64 neuronami w warstwie ukrytej poprawnie rozpoznała 39 z 347 wiadomości Bearish. To 11% tej klasy.

![Macierz pomyłek MLP i Word2Vec](results/krok-2-05-1.png)

W ciągu 20 epok strata treningowa stopniowo spadała. Strata walidacyjna wahała się między epokami i zakończyła trening na poziomie 0.9766.

![Strata treningowa i walidacyjna MLP w 20 epokach](results/krok-2-05-2.png)

### FinBERT

Model dostrojony przez trzy epoki osiągnął najwyższy F1-Macro (0.8417). Rozpoznał 274 z 347 wiadomości Bearish i 386 z 475 Bullish. W obu klasach najczęstszą pomyłką było przypisanie wiadomości do klasy Neutral.

![Macierz pomyłek FinBERT z porównania modeli](results/krok-3-02-1.png)

### FinBERT z wagami klas

W dodatkowym treningu zastosowano ważoną funkcję straty oraz zapis punktów kontrolnych po każdej epoce. Ten przebieg z kroku 4 przygotował model do analizy tickerów.

| Epoka | Strata treningowa | Strata walidacyjna | F1-Macro | Accuracy |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.4910 | 0.5404 | 0.7629 | 0.7986 |
| 2 | 0.2733 | 0.4162 | 0.8290 | 0.8673 |
| 3 | 0.1542 | 0.4862 | 0.8363 | 0.8735 |

![Macierz pomyłek FinBERT po treningu z wagami klas](results/krok-4-07-1.png)

## Analiza tickerów

Końcowa komórka kroku 4 użyła `checkpoint-1791` i objęła oba podzbiory TFNS. W 4 914 z 11 931 tweetów wykryto co najmniej jeden ticker. Ponieważ jeden tweet może dotyczyć kilku instrumentów, powstały 6 624 pary tweet–ticker. Spośród 1 373 unikalnych symboli 61 spełniło próg 15 wzmianek.

### Najczęściej omawiane instrumenty

DIA był najczęściej rozpoznawanym tickerem (505 wzmianek). Kolejne miejsca zajęły TGT (284) i QQQ (261). TSLA znalazła się na dziesiątym miejscu (131).

![15 najczęściej omawianych spółek i aktywów](results/krok-4-10-1.png)

### Polaryzacja sentymentu

Kod przypisuje predykcjom negatywnym −1, neutralnym 0, a pozytywnym +1. Wynik instrumentu jest średnią tych wartości. Najwyższy wynik miał LOW (+0.597), a najniższy TJX (−0.737).

![Dziesięć najwyższych i dziesięć najniższych średnich ocen sentymentu](results/krok-4-10-2.png)

### Mapa sentymentu

Oś pozioma pokazuje liczbę wzmianek w skali logarytmicznej. Oś pionowa przedstawia średni sentyment. Wielkość punktu rośnie wraz z liczbą wzmianek. Kolor zielony oznacza wynik powyżej +0.2, czerwony poniżej −0.2, a szary przedział między tymi progami.

![Mapa sentymentu i popularności 61 tickerów](results/krok-4-10-3.png)

### Studium przypadku Tesli (TSLA)

Wśród 131 tweetów o Tesli dominowały wiadomości neutralne. Różnica między 22 pozytywnymi i 37 negatywnymi ocenami daje średni sentyment −0.115. Odchylenie standardowe wyniosło 0.664, a średnia pewność predykcji 0.951.

| Klasa | Liczba tweetów | Udział |
| --- | ---: | ---: |
| Bearish | 37 | 28.2% |
| Neutral | 72 | 55.0% |
| Bullish | 22 | 16.8% |

![Rozkład sentymentu dla Tesli w 131 tweetach](results/krok-4-10-4.png)

## Układ projektu

- [sentiment.ipynb](sentiment.ipynb) zawiera główny przebieg z 13 komórkami kodu i 9 wykresami. Każdy wykres znajduje się przy komórce, która go wygenerowała.
- [colab/warianty.ipynb](colab/warianty.ipynb) zawiera 8 pozostałych komórek przygotowawczych i eksperymentalnych z kroku 4. Warianty z 26 i 59 tickerami mają własne wyniki. Wariant z 26 tickerami daje ranking z TSLA na pierwszym miejscu (121 wzmianek).
- [results/](results/) zawiera pliki PNG z głównego przebiegu. [Strona HTML](https://r0bson91.github.io/NLP-Sentiment-Analysis/) pokazuje ten sam przebieg i pozwala rozwinąć kod.
- [requirements.txt](requirements.txt) zestawia zależności na podstawie logów Colaba. [Licencja MIT](LICENSE) obejmuje kod projektu. Zbiór TFNS i model [ProsusAI/finbert](https://huggingface.co/ProsusAI/finbert) mają własne warunki użytkowania.

Źródłem kodu i wykresów są cztery notebooki Colab. Metadane komórek wskazują plik źródłowy, numer komórki i skrót SHA-256 opublikowanego kodu. Dla komórek z redakcją komentarzy i komunikatów zachowano też skrót oryginału.

| Plik źródłowy | Główny notebook | Warianty |
| --- | --- | --- |
| `Krok_1_Random_Forest_Baseline.ipynb` | 1–4 | — |
| `Krok_2_Word2Vec_MLP.ipynb` | 1–5 | — |
| `KROK_3_Armata_FinBERT.ipynb` | 1–2 | — |
| `Krok_4_Dalsze_badania.ipynb` | 7, 10 | 1–6, 8, 9 |

## Uruchamianie

Do obejrzenia wyników wystarczy [strona projektu](https://r0bson91.github.io/NLP-Sentiment-Analysis/). Do wykonania kodu pobierz `sentiment.ipynb` i otwórz go w świeżym środowisku Google Colab. Wybierz GPU dla FinBERT. Kod pobiera dane, model i zasoby NLTK z internetu.

1. Wykonaj krok 1, aby wczytać dane, przygotować TF-IDF i wytrenować Random Forest.
2. Wykonaj krok 2. Pierwsza komórka zawiera zapis przerwania `KeyboardInterrupt`. Przy ponownym uruchomieniu poczekaj na jej zakończenie. Losowość Word2Vec i MLP może zmienić wynik kolejnego treningu.
3. Uruchom krok 3. Jeżeli po aktualizacji pakietów Colab wymaga restartu, ponownie wykonaj komórkę przygotowującą dane i tokenizer przed treningiem.
4. Wykonaj komórkę 7 kroku 4, aby zapisać punkty kontrolne. Przy wczytywaniu modelu zapisany log zgłasza rozbieżność nazw parametrów LayerNorm. Szczegóły są dostępne po rozwinięciu komunikatu.
5. Uruchom komórkę 10 kroku 4 w tym samym katalogu. Zapisuje wykresy, zestawienia CSV i podsumowanie. Jeśli testujesz wcześniejsze warianty, użyj osobnych katalogów, ponieważ mają te same nazwy plików wynikowych.

Lokalnie użyj osobnego środowiska Python 3.12 i zainstaluj biblioteki poleceniem `python -m pip install -r requirements.txt`. Oryginalne polecenia `!pip` w notebooku mogą zmienić wersje pakietów. Wyniki w repozytorium pochodzą z zapisanych przebiegów Colaba.
