# Sistema de IA Agêntica para Triagem Cardiológica

Este projeto utiliza Machine Learning clássico combinado com IA Agêntica (LLMs) para prever o risco de doenças cardíacas com base em exames clínicos e gerar laudos automatizados com supervisão médica.

---

### 1. Pré-requisitos e Instalação

Para rodar todo o projeto (desde a análise de dados até a interface gráfica final), você precisa instalar as dependências. Abra o seu terminal e execute os seguintes comandos separadamente:

* `pip install pandas`
* `pip install numpy`
* `pip install plotly`
* `pip install scikit-learn`
* `pip install xgboost`
* `pip install lightgbm`
* `pip install langchain`
* `pip install langchain-openai`
* `pip install langgraph`

*(Nota: O módulo `tkinter`, utilizado para construir a interface gráfica do sistema final, já vem embutido por padrão nas instalações do Python).*

---

### 2. Configuração da Chave de API (Obrigatório)

O aplicativo final (`sistema.py`) utiliza o modelo da OpenAI (ChatGPT) como o motor de raciocínio da IA Agêntica. Antes de executar o sistema, você **precisa** inserir a sua chave de API:

1. Abra o arquivo `sistema.py` no seu editor de código.
2. Localize a linha de configuração (próxima à linha 21).
3. Substitua o texto `"SUA CHAVE DE API AQUI"` pela sua chave real gerada na plataforma da OpenAI: https://platform.openai.com/home
   
   ```python
   os.environ["OPENAI_API_KEY"] = "SUA CHAVE DE API AQUI"

---

### 3. Passo a Passo de Execução
O projeto foi construído de forma modular. Siga a ordem exata abaixo para reproduzir os resultados e abrir o sistema corretamente:

#### Passo 1: Análise e Limpeza de Dados
Arquivo: EDA_tratamento_dados.ipynb

- O que fazer: Execute todas as células deste notebook. Ele lerá a base de dados bruta (heart.csv), realizará a Análise Exploratória (EDA), tratará os dados e gerará automaticamente o arquivo heart_limpo.csv na pasta raiz.



#### Passo 2: Treinamento e Seleção do Modelo de ML
Arquivo: finalizado.ipynb

- O que fazer: Com o heart_limpo.csv disponível na mesma pasta(todos na mesma pasta), rode todas as células deste notebook. Ele carrega os dados processados, aplica as transformações necessárias (OneHotEncoder, StandardScaler) e realiza o treinamento de diversos modelos de Machine Learning (Random Forest, XGBoost, SVM, etc.), validando a precisão do algoritmo que será usado no sistema final.




#### Passo 3: Execução da Aplicação Final (Interface Gráfica)
Arquivo: sistema.py

- O que fazer: Certifique-se de que a chave da API foi configurada (conforme Passo 2) e que o arquivo heart_limpo.csv está na mesma pasta do script. No terminal, execute o comando:

```Bash
python sistema.py
```
Resultado: A interface gráfica (GUI) será iniciada. O sistema treinará o modelo preditivo no backend, lerá os dados médicos inseridos no formulário, acionará a inteligência artificial para realizar o cálculo de risco e gerará um laudo técnico para aprovação do profissional de saúde.

   
