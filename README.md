Markdown
# MLP from Scratch in NumPy

Нейросеть с одним скрытым слоем (ReLU → Sigmoid) на чистом NumPy:
ручной forward/backward pass, инициализация Хэ/Ксавье, логирование
loss/accuracy и визуализация границы решений через `meshgrid`.

## Результаты

| Датасет | Архитектура | Эпох | Train loss | Test loss | Test accuracy |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `make_classification` (linear) | `MLP(10, 2)` | 500 | 0.04744 | 0.10441 | 0.95 |
| `make_moons` | `MLP(15, 2)` | 1000 | 0.13779 | 0.17371 | 0.95 |
| `make_circles` | `MLP(3, 2)` | 1000 | 0.15756 | 0.12972 | 1.00 |

## Проверки

- Sanity check для `log_loss` на константном предсказании `0.5`: `0.69315` ($\approx \ln 2$).
- `assert` размерностей всех градиентов в `backward()`.
- Эксперимент с 3 ReLU-нейронами на `make_circles` (четырёхугольная граница решений).

## Запуск

```bash
pip install -r requirements.txt