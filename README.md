# Leitor Automático de Curvas de Bombas

Dashboard interativo completo para leitura automática de fotos de curvas de bombas (H×Q, Iso-η, NPSHr, Iso-Potência, Limites POR/AOR, BEP, Curva do Sistema e parâmetros personalizados), remoção inteligente e marcação interativa de **Grade de Fundo**, análise 2D, banco SQLite (SQLAlchemy), agregações DuckDB e relatórios Matplotlib PNG / Plotly HTML.

## Publicar gratuitamente na nuvem (Render Free — R$ 0, sem cartão)

[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/kalilkalilmartins-bit/leitor-curvas-bombas)

Clique no botão acima, entre com sua conta do GitHub no Render (plano **Free** — não pede cartão de crédito) e clique em **Apply**. Em poucos minutos o Render gera seu link público permanente `https://leitor-curvas-bombas.onrender.com`.

## Rodar localmente com Docker

```bash
docker build -t leitor-curvas-bombas .
docker run -p 8501:8501 leitor-curvas-bombas
```

## Rodar localmente com Python 3.10+

Instale o **Tesseract OCR** na máquina e execute:

```bash
pip install -r requirements.txt
uvicorn server:app --host 0.0.0.0 --port 8501
```
