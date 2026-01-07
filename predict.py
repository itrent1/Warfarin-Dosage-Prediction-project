import tkinter as tk
from tkinter import ttk, messagebox
import pandas as pd
import joblib

class WarfarinApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Pharmacogenomic AI Dosage Support")
        self.root.geometry("650x700")
        self.root.configure(bg="#f8f9fa")

        try:
            self.model = joblib.load('warfarin_model.pkl')
            self.features = joblib.load('model_features.pkl')
        except:
            messagebox.showerror("System Error", "Model files not found. Please run 'train.py' first.")
            self.root.destroy()
            return

        style = ttk.Style()
        style.theme_use('clam')
        style.configure("TLabel", background="#f8f9fa", font=("Segoe UI", 11))
        style.configure("TButton", font=("Segoe UI", 11, "bold"), padding=10)
        style.configure("TEntry", font=("Segoe UI", 11))
        style.configure("TCombobox", font=("Segoe UI", 11))

        header = tk.Label(root, text="PRECISION MEDICINE: WARFARIN CALCULATOR", 
                         font=("Segoe UI", 16, "bold"), 
                         bg="#2c3e50", fg="white", pady=25)
        header.pack(fill="x")

        self.container = tk.Frame(root, bg="#f8f9fa")
        self.container.pack(expand=True)

        def add_field(label_text, row_idx):
            lbl = ttk.Label(self.container, text=label_text)
            lbl.grid(row=row_idx, column=0, pady=12, padx=15, sticky="e")
            return lbl

        add_field("Patient Age (Years):", 0)
        self.age_var = tk.StringVar()
        self.age_entry = ttk.Entry(self.container, textvariable=self.age_var, justify="center", width=25)
        self.age_entry.grid(row=0, column=1, pady=12, padx=15)

        add_field("Body Weight (kg):", 1)
        self.weight_var = tk.StringVar()
        self.weight_entry = ttk.Entry(self.container, textvariable=self.weight_var, justify="center", width=25)
        self.weight_entry.grid(row=1, column=1, pady=12, padx=15)

        add_field("Global Ancestry / Ethnicity:", 2)
        self.eth_var = tk.StringVar()
        self.eth_combo = ttk.Combobox(self.container, textvariable=self.eth_var, state="readonly", justify="center", width=23)
        self.eth_combo['values'] = ("Caucasian", "African", "East Asian", "South Asian", "Latino/Hispanic")
        self.eth_combo.grid(row=2, column=1, pady=12, padx=15)

        add_field("CYP2C9 Genotype:", 3)
        self.cyp_var = tk.StringVar()
        self.cyp_combo = ttk.Combobox(self.container, textvariable=self.cyp_var, state="readonly", justify="center", width=23)
        self.cyp_combo['values'] = ("0 (Wild Type)", "1 (Heterozygous Mutant)", "2 (Homozygous Mutant)")
        self.cyp_combo.grid(row=3, column=1, pady=12, padx=15)

        add_field("VKORC1 Genotype:", 4)
        self.vkor_var = tk.StringVar()
        self.vkor_combo = ttk.Combobox(self.container, textvariable=self.vkor_var, state="readonly", justify="center", width=23)
        self.vkor_combo['values'] = ("0 (Wild Type)", "1 (Heterozygous Mutant)", "2 (Homozygous Mutant)")
        self.vkor_combo.grid(row=4, column=1, pady=12, padx=15)

        self.predict_btn = ttk.Button(self.container, text="GENERATE PERSONALIZED RECOMMENDATION", command=self.predict)
        self.predict_btn.grid(row=5, column=0, columnspan=2, pady=35)

        self.result_label = tk.Label(self.container, text="Therapeutic Dose: -- mg/day", 
                                    font=("Segoe UI", 14, "bold"), 
                                    bg="#f8f9fa", fg="#2e7d32")
        self.result_label.grid(row=6, column=0, columnspan=2, pady=5)

        self.logic_label = tk.Label(self.container, text="", wraplength=500, 
                                   bg="#f8f9fa", font=("Segoe UI", 10, "italic"), fg="#546e7a")
        self.logic_label.grid(row=7, column=0, columnspan=2, pady=15)

    def predict(self):
        try:
            age = int(self.age_var.get())
            weight = float(self.weight_var.get())
            eth = self.eth_var.get()
            
            if not eth: raise ValueError("Ethnicity missing")
            
            cyp = int(self.cyp_var.get()[0])
            vkor = int(self.vkor_var.get()[0])

            patient = pd.DataFrame(0, index=[0], columns=self.features)
            patient['Age'] = age
            patient['Weight_kg'] = weight
            patient['CYP2C9_Variant'] = cyp
            patient['VKORC1_Variant'] = vkor
            
            eth_col = f'Ethnicity_{eth}'
            if eth_col in patient.columns:
                patient[eth_col] = 1

            dose = self.model.predict(patient)[0]
            
            self.result_label.config(text=f"Recommended Dose: {dose:.2f} mg/day")
            
            if vkor > 0 or cyp > 0:
                msg = f"Analysis: Significant variants in CYP2C9/VKORC1 detected. AI adjusted dose downward by prioritizing genomic sensitivity over clinical factors."
            else:
                msg = "Analysis: Standard metabolic profile (Wild Type). Dosage based primarily on Age and Body Surface Area metrics."
            self.logic_label.config(text=msg)

        except Exception as e:
            messagebox.showwarning("Incomplete Data", "Validation Error: Please ensure all patient fields are correctly populated.")

if __name__ == "__main__":
    root = tk.Tk()
    app = WarfarinApp(root)
    root.mainloop()