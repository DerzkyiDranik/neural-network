import numpy as np

from network import Network

def generate_data(size=500, seed=42):
    rng = np.random.default_rng(seed)
    
    data = []
    
    for _ in range(size):
        inputs = rng.uniform(0, 5, size=2)
        
        x1, x2 = inputs
        
        targets = np.array([
            2 * x1 + 3 * x2,
            3 * x1 + 2 * x2,
            4 * x1 + 2 * x2
        ])
        
        data.append((inputs, targets))
        
    return data

def split_data(data, seed=42):
    rng = np.random.default_rng(seed)
    
    indices = rng.permutation(len(data))
    
    train_end = int(len(data) * 0.7)
    validation_end = int(len(data) * 0.85)
    
    train_data = [
        data[i] for i in indices[:train_end]
    ]
    
    validation_data = [
        data[i] for i in indices[train_end:validation_end]
    ]
    
    test_data = [
        data[i] for i in indices[validation_end:]
    ]
    
    return train_data, validation_data, test_data

def main():
    data = generate_data()
    
    train_data, validation_data, test_data = split_data(data)
    
    print("Размеры выборок:")
    print(f"Train:{len(train_data)}")
    print(f"Validation:{len(validation_data)}")
    
    network = Network(
        layer_sizes=[2, 4, 3],
        learning_rate=0.001
    )
    
    history = network.train(
        train_data, 
        validation_data=validation_data,
        epochs=5000,
        batch_size=16,
        patience=300
    )
    
    print("\nИстория обучения:")
    
    for record in history[-5:]:
        print(record)    
        
    train_loss = network.evaluate(train_data)
    validation_loss = network.evaluate(validation_data)
    test_loss = network.evaluate(test_data)
    
    print("\nРузультаты обучения:")
    print(f"Train Loss: {train_loss:.6f}")
    print(f"Validation Loss:{validation_loss:.6f}")
    print(f"Test Loss: {test_loss:.6f}")
    
    print("\nПредсказания на тестовых данных:")
    
    for inputs, targets in test_data[:5]:
        prediction = network.predict(inputs)
        
        print(f"\nВход: {inputs}")
        print(f"Ожидалось:{targets}")
        print(f"Получено:{prediction}")
        print(f"Ошибка:{np.abs(targets - prediction)}")
        
    network.save("model.npz")
    
    original_prediction = network.predict([2, 2])
    
    loaded_network = Network(
        layer_sizes=[2, 4, 3],
        learning_rate=0.001
    )
    
    loaded_network.load("model.npz")
    
    loaded_prediction = loaded_network.predict([2, 2])
    
    print("\nПроверка сохранения модели:")
    print("До загрузки:", original_prediction)
    print("После загрузки:", loaded_prediction)
    print("Предсказания совпадают:", np.allclose(original_prediction, loaded_prediction))

if __name__ == "__main__":
    main()
