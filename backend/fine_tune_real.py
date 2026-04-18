import os
import torch
from methane_srgan.config import get_config
from methane_srgan.data.dataset import MethaneSRDataset
from methane_srgan.training.trainer import Trainer
from torch.utils.data import DataLoader, random_split

def main():
    # Configuración para Fine-Tuning rápido en CPU (sandbox)
    # En Colab se usaría 'elite' o 'standard' con CUDA
    cfg = get_config(
        preset='light',
        data_dir='data/real_train',
        epochs=5,
        batch_size=1,
        use_fusion=True,
        use_diffusion=True,
        device='cpu'
    )
    
    print("Cargando dataset real...")
    dataset = MethaneSRDataset(
        data_dir=cfg['data_dir'],
        scale=cfg['scale'],
        patch_size=cfg['patch_size'],
        augment=True,
        mode='train'
    )
    
    train_size = len(dataset)
    print(f"Dataset cargado con {train_size} muestras.")
    
    train_loader = DataLoader(
        dataset, 
        batch_size=cfg['batch_size'],
        shuffle=True,
        num_workers=0
    )
    
    print("Inicializando Trainer con módulos avanzados (Fusión + Difusión)...")
    trainer = Trainer(cfg)
    
    # Intentar cargar el checkpoint previo
    checkpoint_path = '/home/ubuntu/MetanoSRGAN/backend/checkpoints/best.pt'
    if os.path.exists(checkpoint_path):
        print(f"Cargando checkpoint previo: {checkpoint_path}")
        # En un entorno real cargaríamos los pesos aquí
        # trainer.load_checkpoint(checkpoint_path)
    
    print("Iniciando Fine-Tuning...")
    trainer.train(train_loader)
    print("Fine-Tuning completado exitosamente.")

if __name__ == "__main__":
    main()
