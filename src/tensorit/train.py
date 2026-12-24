'''
This file contains the functions to  train the TNN model. 
author: Safa Hamreras
'''

import time
import torch


def full_train(epochs,optimizer,criterion,model,train_loader,val_loader,patience):

    '''
    This function trains the TNN model using the specified optimizer and loss function.
    It also implements early stopping based on the validation accuracy.
    '''
    
    acc_train,acc_val,loss_train,loss_val, training_times = [[] for _ in range(5)]
    best_val_acc = 0
    curr_patience = 0
    training_time = 0
    previous_training_time = 0
    
    for epoch in range(epochs):
        start_time = time.time()
        model.train()
        total_loss = 0
        correct_predictions = 0
        total_samples = 0
        for images, labels in train_loader:
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total_samples += labels.size(0)
            correct_predictions += (predicted == labels).sum().item()
        

        average_loss = total_loss / len(train_loader)
        accuracy = correct_predictions / total_samples 
        end_time = time.time()
        training_time = end_time - start_time
        training_time = training_time + previous_training_time #current + previous
        previous_training_time = training_time
        training_times.append(training_time)
        acc_train.append(accuracy)
        loss_train.append(average_loss)

        model.eval()
        total_loss_val = 0
        correct_val = 0
        samples_val = 0

        with torch.no_grad():
            for inputs, labels in val_loader:
                outputs = model(inputs)
                total_loss_val += criterion(outputs, labels).item()
                _, predicted = torch.max(outputs, 1)
                correct_val += (predicted == labels).sum().item()
                samples_val += labels.size(0)

            val_accuracy = correct_val / samples_val
            val_loss = total_loss_val / len(val_loader)
            acc_val.append(val_accuracy)
            loss_val.append(val_loss)

            print(f"Epoch [{epoch+1}/{epochs}], Loss_train: {average_loss:.4f}, Accuracy_train: {accuracy:.4f} \n"
                  f"Loss_val: {val_loss:.4f}, Accuracy_val: {val_accuracy:.4f}")

            if val_accuracy >= best_val_acc:
                best_val_acc = val_accuracy
                curr_patience = 0
            else:
                curr_patience += 1

            if curr_patience == patience:
                print(f"The training is stopped because the maximum value of patience (patience={patience}) was reached.")
                break

    return acc_train,acc_val,loss_train,loss_val, training_times




def layerwise_train(epochs,optimizer,criterion,model,train_loader, val_loader, patience, layer_specifications ):
    '''
    This function trains newly added layers to a trained model in slice-wise manner and
    fine-tuning the model after adding each layer.
    This only a first working version. it will be extended.'''

    for i in range(layer_specifications["layers_count"]): 
        
        tnn_model = model.add_mpo_layer(layer_specifications["bond_d"], layer_specifications["tensor_count"]) # add new layer to the model
        optimizer.add_param_group({"params": tnn_model.hidden[-3:].parameters()}) # train the new layer too
        #layer wise
        print(f"Training the added layer {i+1}...")
        performance = full_train(epochs,optimizer,criterion,tnn_model,train_loader,val_loader,patience)

        i += 1

    model.requires_grad_(True) #unfreeze all layers for final global finetuning

    print("\nStarting the final global finetuning of the model...\n")
    
    performance = full_train(epochs,optimizer,criterion,tnn_model,train_loader,val_loader,patience)


    return performance


