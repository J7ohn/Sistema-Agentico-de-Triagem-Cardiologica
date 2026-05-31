import tkinter as tk
from tkinter import ttk, messagebox, scrolledtext
import pandas as pd
import os

# --- Importações de Machine Learning ---
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier

# --- Importações Modernas do LangChain e LangGraph ---
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent

# ==========================================
# 0. CONFIGURAÇÃO DA CHAVE DE API (LLM)
# ==========================================
os.environ["OPENAI_API_KEY"] = "SUA CHAVE DE API AQUI" # COLOQUE SUA CHAVE AQUI

# ==========================================
# 1. TREINAMENTO DO MODELO (O "CÉREBRO" MATEMÁTICO)
# ==========================================
print("Treinando o modelo de Machine Learning...")
try:
    df = pd.read_csv('heart_limpo.csv', sep=';').dropna()
    X = df.drop(columns=['HeartDisease'])
    y = df['HeartDisease']

    colunas_categoricas = ['Sex', 'ChestPainType', 'RestingECG', 'ExerciseAngina', 'ST_Slope']
    colunas_numericas = ['Age', 'RestingBP', 'Cholesterol', 'FastingBS', 'MaxHR', 'Oldpeak']

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), colunas_numericas),
            ('cat', OneHotEncoder(handle_unknown='ignore'), colunas_categoricas)
        ])

    modelo_final = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', RandomForestClassifier(n_estimators=150, max_depth=5, random_state=0))
    ])

    modelo_final.fit(X, y)
    print("Modelo treinado com sucesso!")
except Exception as e:
    print(f"Erro ao carregar o CSV: {e}")

# ==========================================
# 2. DEFINIÇÃO DAS FERRAMENTAS DO LANGCHAIN (TOOL USE)
# ==========================================
@tool
def calcular_risco_cardiaco(age: int, sex: str, chest_pain: str, resting_bp: int, cholesterol: float, 
                            fasting_bs: int, resting_ecg: str, max_hr: int, exercise_angina: str, 
                            oldpeak: float, st_slope: str) -> str:
    """
    Ferramenta computacional para prever risco cardíaco. 
    Passe os dados clínicos do paciente para receber a probabilidade de doença cardíaca.
    """
    dados = pd.DataFrame([{
        'Age': age, 'Sex': sex, 'ChestPainType': chest_pain, 'RestingBP': resting_bp,
        'Cholesterol': cholesterol, 'FastingBS': fasting_bs, 'RestingECG': resting_ecg,
        'MaxHR': max_hr, 'ExerciseAngina': exercise_angina, 'Oldpeak': oldpeak, 'ST_Slope': st_slope
    }])
    
    classe = modelo_final.predict(dados)[0]
    probabilidade = modelo_final.predict_proba(dados)[0][1] * 100
    
    if classe == 1:
        return f"ALTO RISCO (Probabilidade: {probabilidade:.2f}% de doença cardíaca)."
    else:
        return f"BAIXO RISCO (Probabilidade: {probabilidade:.2f}% de doença cardíaca)."

# Inicializa o Agente
llm = ChatOpenAI(temperature=0, model="gpt-3.5-turbo")
ferramentas = [calcular_risco_cardiaco]
agente = create_react_agent(llm, ferramentas)

# ==========================================
# 3. INTERFACE GRÁFICA (TKINTER)
# ==========================================
class AppTriagem:
    def __init__(self, root):
        self.root = root
        self.root.title("Sistema Agêntico de Triagem Cardiológica")
        self.root.geometry("850x700")
        
        # --- Layout Principal ---
        tk.Label(root, text="📝 Solicitação do Médico:", font=("Arial", 11, "bold")).pack(pady=5)
        
        self.entrada_texto = tk.Text(root, height=2, width=80)
        self.entrada_texto.insert(tk.END, "Faça a triagem clínica deste paciente e explique o resultado final justificando com os exames.")
        self.entrada_texto.pack(pady=5)
        
        # --- Frame de Dados do Paciente (Formulário) ---
        frame_dados = tk.LabelFrame(root, text="Dados Clínicos do Paciente", font=("Arial", 10, "bold"))
        frame_dados.pack(pady=10, fill="x", padx=20)
        
        self.inputs = {} # Dicionário para guardar os campos
        
        # Função auxiliar para criar os campos alinhados
        def criar_campo(label, var_name, row, col, tipo='entry', valores=None):
            tk.Label(frame_dados, text=label).grid(row=row, column=col*2, padx=5, pady=5, sticky='e')
            if tipo == 'entry':
                campo = tk.Entry(frame_dados, width=12)
                campo.grid(row=row, column=col*2+1, padx=5, pady=5, sticky='w')
                self.inputs[var_name] = campo
            elif tipo == 'combo':
                campo = ttk.Combobox(frame_dados, values=valores, width=10, state='readonly')
                campo.grid(row=row, column=col*2+1, padx=5, pady=5, sticky='w')
                campo.current(0) # Seleciona o primeiro por padrão
                self.inputs[var_name] = campo

        # Linha 0
        criar_campo("Idade (Age):", "age", 0, 0)
        criar_campo("Sexo (Sex):", "sex", 0, 1, 'combo', ['M', 'F'])
        criar_campo("Dor no Peito (ChestPain):", "chest_pain", 0, 2, 'combo', ['TA', 'ATA', 'NAP', 'ASY'])
        criar_campo("Pressão (RestingBP):", "resting_bp", 0, 3)
        
        # Linha 1
        criar_campo("Colesterol:", "cholesterol", 1, 0)
        criar_campo("Glicemia > 120? (FastingBS):", "fasting_bs", 1, 1, 'combo', ['0', '1'])
        criar_campo("ECG (RestingECG):", "resting_ecg", 1, 2, 'combo', ['Normal', 'ST', 'LVH'])
        criar_campo("Freq. Máxima (MaxHR):", "max_hr", 1, 3)

        # Linha 2
        criar_campo("Angina Exer. (ExerciseAngina):", "exercise_angina", 2, 0, 'combo', ['Y', 'N'])
        criar_campo("Oldpeak (Depressão ST):", "oldpeak", 2, 1)
        criar_campo("Inclin. ST (ST_Slope):", "st_slope", 2, 2, 'combo', ['Up', 'Flat', 'Down'])

        # Preenchendo valores padrão para facilitar os testes
        self.inputs["age"].insert(0, "55")
        self.inputs["resting_bp"].insert(0, "140")
        self.inputs["cholesterol"].insert(0, "250")
        self.inputs["max_hr"].insert(0, "120")
        self.inputs["oldpeak"].insert(0, "1.5")
        
        # --- Botão e Logs ---
        self.btn_executar = tk.Button(root, text="🤖 Iniciar Agente de Triagem", command=self.executar_agente, bg="lightblue", font=("Arial", 11, "bold"))
        self.btn_executar.pack(pady=10)
        
        tk.Label(root, text="📊 Registro de Etapas (Logs) e Laudo Final:", font=("Arial", 11, "bold")).pack(pady=5)
        self.log_area = scrolledtext.ScrolledText(root, width=95, height=13)
        self.log_area.pack(pady=5)

    def registrar_log(self, texto):
        self.log_area.insert(tk.END, texto + "\n")
        self.log_area.see(tk.END)
        self.root.update()

    def executar_agente(self):
        solicitacao = self.entrada_texto.get("1.0", tk.END).strip()
        self.log_area.delete("1.0", tk.END)
        
        self.registrar_log("[ROUTING] Analisando intenção do usuário...")
        
        # Capturando e validando os dados do formulário
        try:
            dados_paciente = {
                "age": int(self.inputs["age"].get()),
                "sex": self.inputs["sex"].get(),
                "chest_pain": self.inputs["chest_pain"].get(),
                "resting_bp": int(self.inputs["resting_bp"].get()),
                "cholesterol": float(self.inputs["cholesterol"].get()),
                "fasting_bs": int(self.inputs["fasting_bs"].get()),
                "resting_ecg": self.inputs["resting_ecg"].get(),
                "max_hr": int(self.inputs["max_hr"].get()),
                "exercise_angina": self.inputs["exercise_angina"].get(),
                "oldpeak": float(self.inputs["oldpeak"].get()),
                "st_slope": self.inputs["st_slope"].get()
            }
        except ValueError:
            self.registrar_log("[ERRO] Valores inválidos! Verifique se digitou apenas números em idade, pressão, colesterol, freq máxima e oldpeak.")
            messagebox.showerror("Erro de Formato", "Por favor, preencha os campos numéricos corretamente.")
            return

        self.registrar_log("[ROUTING] Intenção confirmada: Triagem. Acionando Agente...\n")
        
        prompt_agente = f"""
        {solicitacao}
        
        Dados do paciente informados no sistema:
        {dados_paciente}
        
        [PADRÃO REFLECTION]: Reflita sobre os dados fornecidos. Gere um laudo profissional e detalhado explicando o resultado.
        """
        
        self.registrar_log("[TOOL USE] Agente acionando a ferramenta de Machine Learning...")
        
        try:
            # Executa o LangGraph
            resposta_dict = agente.invoke({"messages": [("user", prompt_agente)]})
            resposta_agente = resposta_dict["messages"][-1].content
            
            self.registrar_log("\n[REFLECTION] Laudo gerado pelo LLM:")
            self.registrar_log("-" * 60)
            self.registrar_log(resposta_agente)
            self.registrar_log("-" * 60 + "\n")
            
            self.registrar_log("[HUMAN-IN-THE-LOOP] Aguardando validação do profissional de saúde...")
            
            aprovado = messagebox.askyesno("Supervisão Médica", f"LAUDO GERADO:\n\n{resposta_agente}\n\nVocê aprova a emissão deste laudo no prontuário?")
            
            if aprovado:
                self.registrar_log("✅ [CONTROLE DE RISCO] Laudo APROVADO e assinado pelo médico.")
            else:
                self.registrar_log("❌ [CONTROLE DE RISCO] Laudo REJEITADO pelo médico. Solicite novos exames.")
                
        except Exception as e:
            self.registrar_log(f"Erro na execução do agente: {e}")

if __name__ == "__main__":
    root = tk.Tk()
    app = AppTriagem(root)
    root.mainloop()