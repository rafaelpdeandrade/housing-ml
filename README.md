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
<img width="666" height="523" alt="image" src="https://github.com/user-attachments/assets/e2ebd0ed-fae7-40fa-b0b3-220e726f9330" />
<br> <br>
**Estrutura final de pastas:**
<br> <br>
<img width="663" height="233" alt="image" src="https://github.com/user-attachments/assets/dac2a9da-4ca3-4d0e-a5cf-6cb920875499" />
