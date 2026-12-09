# Music Recommendation System (ML) — Streamlit prototype

Content-based ұсыныс жүйесі: **BoW / TF-IDF / LSA + cosine similarity**.
Сайтта жарық және қараңғы тақырып ауыстырғышы бар (оң жақ жоғарыда «Dark mode»).

## Іске қосу
```bash
python -m venv venv
venv\Scripts\activate        # Windows  (Linux/Mac: source venv/bin/activate)
pip install -r requirements.txt
python -m streamlit run app.py
```
Браузерде http://localhost:8501 ашылады.

## Құрылым
- `app.py` — веб-қосымша (5 бет: Ұсыныс, Деректер және EDA, Модельдерді салыстыру, Бағалау және қателер, Жоба туралы)
- `ml_core.py` — деректерді тазалау, модельдер, бағалау (Streamlit-сіз)
- `ui_kit.py` — дизайн, тақырыптар, карточкалар, график стилі
- `sample_music.csv` — demo деректер (әдейі бірнеше бос мән мен дубликат қосылған)
- `.streamlit/config.toml` — негізгі түс

## Критерийлерге сәйкестік
| Критерий | Қайда |
|---|---|
| Деректерді дайындау және EDA | «Деректер және EDA»: тазалау қадамдары, бос мәндер кестесі, статистика, 6 график |
| Модельдерді салыстыру | «Модельдерді салыстыру»: базалық + 3 модель, салыстырмалы талдау |
| Модельді бағалау | «Бағалау және қателер»: confusion matrix, қате болжамдар, шектеулер |

## Модельдер
- Ұсыныс: Random (базалық), BoW, TF-IDF, TF-IDF + SVD (LSA). Метрикалар: Precision@K, Recall@K, HitRate@K, MRR.
- Жанрды болжау: Majority class (базалық), Logistic Regression, Linear SVM, Naive Bayes. Метрикалар: Accuracy, Precision, Recall, F1.
- Бағалау train/test бөлінісімен жүреді; жанр мәтінге қосылмайды (data leakage жоқ).

## Дерекқор
Әдепкі — `sample_music.csv`. Өз CSV-іңізді (мысалы, TCC CEDs Music Dataset) сол жақ панельден
жүктеп, «Column mapping»-те track / artist / genre / мәтіндік бағандарды көрсетіңіз.
