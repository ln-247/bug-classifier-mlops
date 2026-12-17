
#проверка того, что модель соответствует минимальным требованиям для выпуска   
# - Macro-F1 >= 0.60
# - 100% корректных запросов принимаются
# - 100% некорректных запросов отклоняются
 
from pipeline.train import MIN_MACRO_F1

def quality_gate(metrics):
    return (metrics["macro_f1"] >= MIN_MACRO_F1 and metrics["valid_acceptance_rate"] == 1 and metrics["invalid_rejection_rate"] == 1)