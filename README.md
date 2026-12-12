# Проєкт з інтеграції інформаційних систем

ЛНУ імені Івана Франка, факультет електроніки та комп'ютерних технологій, група ФеІ-44. Бігун Євгеній.

Один сервіс розвивається через три лабораторні: аудіокласифікатор ключових слів
(Google Speech Commands, класи yes / no / up / down; лог-Mel-спектрограми; легка CNN на PyTorch; REST API на FastAPI).

| Папка | Лабораторна |
|---|---|
| [lab1](lab1) | Життєвий цикл ML-моделі: датасет, Mel-спектрограми, CNN, REST API з latency, усе в Docker |
| [lab2](lab2) | Контейнеризація: multi-stage Dockerfile, виміри локально і в контейнері, CI ([ci.yml](.github/workflows/ci.yml)) |
| [lab3](lab3) | CI/CD у GitHub Actions: lint → train → verify → build-push ([ml-pipeline.yml](.github/workflows/ml-pipeline.yml)) |

Датасет у репозиторії не зберігається: його завантажує код (`src/data.py`).
