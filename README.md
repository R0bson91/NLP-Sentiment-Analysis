# Sentiment analysis w domenie finansowej

**Badanie porównawcze skuteczności metod uczenia maszynowego**

Robert Kowalski · SGH · Inżynieria danych – Big Data · 2026

[Pełna analiza z wykresami](https://r0bson91.github.io/NLP-Sentiment-Analysis/) · [Notebook Jupyter](sentiment.ipynb) · [Wykresy PNG](results/)

Projekt porównuje klasyfikację wiadomości finansowych jako Bearish, Bullish i Neutral. Wykorzystuje [Twitter Financial News Sentiment](https://huggingface.co/datasets/zeroshot/twitter-financial-news-sentiment) z 9 543 tweetami treningowymi i 2 388 walidacyjnymi. Główną miarą jest F1-Macro, która nadaje każdej klasie jednakową wagę.

## Wyniki z Colaba

| Model | F1-Macro | Accuracy |
| --- | ---: | ---: |
| Random Forest + TF-IDF | 0.7404 | 0.82 |
| MLP + Word2Vec | 0.4317 | 0.59 |
| FinBERT | 0.8417 | 0.88 |

FinBERT uzyskał najwyższy wynik F1-Macro w porównaniu trzech modeli. Następnie osobny trening z wagami klas dał F1-Macro 0.8363 i accuracy 0.8735. Ten przebieg zapisał punkty kontrolne potrzebne do analizy tickerów.

## Analiza tickerów

Końcowa komórka kroku 4 użyła `checkpoint-1791`. Zidentyfikowała tickery w 4 914 z 11 931 tweetów. Próg 15 wzmianek spełniło 61 instrumentów. Najwięcej wzmianek miał DIA (505). Najwyższy średni sentyment miał LOW (+0.597), a najniższy TJX (−0.737).

![Top 15 instrumentów według liczby wzmianek, końcowy przebieg Colaba](results/krok-4-10-1.png)

Wśród 131 tweetów o Tesli model oznaczył 37 jako negatywne, 72 jako neutralne i 22 jako pozytywne. Średni sentyment wyniósł −0.115.

## Układ projektu

- [sentiment.ipynb](sentiment.ipynb) zawiera główny przebieg z 13 komórkami kodu i 9 wykresami. Każdy wykres znajduje się przy komórce, która go wygenerowała.
- [colab/warianty.ipynb](colab/warianty.ipynb) zawiera 8 pozostałych komórek przygotowawczych i eksperymentalnych z kroku 4. Warianty z 26 i 59 tickerami mają własne wyniki. Wariant z 26 tickerami daje ranking z TSLA na pierwszym miejscu (121 wzmianek).
- [results/](results/) zawiera pliki PNG z głównego przebiegu. [Strona HTML](https://r0bson91.github.io/NLP-Sentiment-Analysis/) pokazuje ten sam przebieg i pozwala rozwinąć kod.
- [requirements.txt](requirements.txt) zestawia zależności na podstawie logów Colaba. [Licencja MIT](LICENSE) obejmuje kod projektu. Zbiór TFNS i model [ProsusAI/finbert](https://huggingface.co/ProsusAI/finbert) mają własne warunki użytkowania.

Źródłem kodu i wykresów są cztery notebooki Colab. Metadane komórek wskazują plik, numer komórki i skrót SHA-256 kodu. Opisy odnoszą się do tych źródeł.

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

## Wykresy głównego przebiegu

- [Random Forest · macierz pomyłek](results/krok-1-04-1.png)
- [MLP · macierz pomyłek](results/krok-2-05-1.png)
- [MLP · krzywa uczenia](results/krok-2-05-2.png)
- [FinBERT · porównanie modeli (0.8417)](results/krok-3-02-1.png)
- [FinBERT · trening ważony (0.8363)](results/krok-4-07-1.png)
- [Najczęściej omawiane instrumenty](results/krok-4-10-1.png)
- [Polaryzacja sentymentu](results/krok-4-10-2.png)
- [Sentyment a liczba wzmianek](results/krok-4-10-3.png)
- [Tesla · rozkład sentymentu](results/krok-4-10-4.png)
