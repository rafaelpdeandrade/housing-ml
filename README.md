# mle-housing-price

**O que estamos construindo:** um sistema que aprende a prever o preço de imóveis a partir de 20 características e o disponibiliza por uma API web. Ele tem duas metades:
* **Treino (offline):** lê o CSV, limpa, treina, mede a qualidade e salva o modelo em disco.
* **Serviço (online):** a API carrega o modelo salvo e responde a pedidos de previsão.
<br> <br>
housing.csv → data.py → train.py → model.joblib + metadata.json  
↓  
cliente → API (FastAPI) → carrega o modelo → devolve o preço
<br> <br>

**Ordem de construção (cada etapa depende apenas das anteriores):**  
<img width="821" height="647" alt="image" src="https://github.com/user-attachments/assets/39361a57-a8a2-492b-a6a7-0f934bf7fdce" />
<br> <br>
**Estrutura final de pastas:**
<br> <br>
<img width="831" height="303" alt="image" src="https://github.com/user-attachments/assets/7f36d6e4-ca2e-47ec-bd04-c517f6cf07c7" />
