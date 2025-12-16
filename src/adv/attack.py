from pickle import TRUE
from random import random
import torch
from torch import autograd
import torch.nn as nn
from torch.nn.modules import loss
import torch.optim as optim
import torchvision.transforms as transforms
import torchvision.datasets as datasets
import torch.nn.functional as F
import numpy as np
from torch.autograd import Variable
TARGET_MULT = 10000.0
use_cuda = torch.cuda.is_available()
# device = torch.device("cuda" if use_cuda else "cpu")
device = torch.device("cpu")

def pgd_s(model, batch, actions, opt, attack_config, t, t_env, hidden_states,verbose=False,  env_id=""):
    # print(actions)
    # aaa
    loss_func = nn.CrossEntropyLoss()
    epsilon=attack_config.epsilon_ball
    agent_inputs = model._build_inputs(batch, t)
    avail_actions = batch["avail_actions"][:, t]
    batch_size = batch.batch_size
    niters = attack_config.attack_niters
    # print(agent_inputs)
    step_size = epsilon / niters
    
    X_adv = Variable(agent_inputs.data, requires_grad=True)
    
    noise_0 = 2 * epsilon * torch.rand(agent_inputs.size()) - epsilon
    X_adv = agent_inputs.data + noise_0     
    noise_0 = torch.clamp(X_adv.data- agent_inputs.data, -epsilon, epsilon)
    X_adv = agent_inputs.data + noise_0

    X_adv = Variable(X_adv, requires_grad=True)

    for i in range(niters):
        logits= model.soft(X_adv, avail_actions, batch_size, t, hidden_states = hidden_states)
        # print(logits)
        # print(actions)
        loss = loss_func(logits, actions)
        opt.zero_grad()
        loss.backward(retain_graph=True)
        eta_0 = step_size * X_adv.grad.data.sign()
        X_adv.data = Variable(X_adv.data + eta_0, requires_grad=True)
        eta_0 = torch.clamp(X_adv.data - agent_inputs.data, -epsilon, epsilon)
        X_adv.data = agent_inputs.data + eta_0
    return X_adv.cpu().data.numpy()

def pgd(model, batch, actions, opt, attack_config, t, t_env, hidden_states,verbose=False,  env_id=""):
    # loss_func = nn.CrossEntropyLoss()
    loss_func = nn.MSELoss()
    epsilon=attack_config.epsilon_ball
    agent_inputs = model._build_inputs(batch, t)
    niters = attack_config.attack_niters
    # print(agent_inputs)
    step_size = epsilon / niters
    
    X_adv = Variable(agent_inputs.data, requires_grad=True)
    
    noise_0 = 2 * epsilon * torch.rand(agent_inputs.size()) - epsilon
    X_adv = agent_inputs.data + noise_0     
    noise_0 = torch.clamp(X_adv.data- agent_inputs.data, -epsilon, epsilon)
    X_adv = agent_inputs.data + noise_0

    X_adv = Variable(X_adv, requires_grad=True)

    for i in range(niters):
        logits= model.soft(X_adv, t, test_mode=True, hidden_states = hidden_states)
        loss = -loss_func(logits, actions)
        # loss = - loss_func(logits[0], actions[0])
        opt.zero_grad()
        loss.backward(retain_graph=True)
        eta_0 = step_size * X_adv.grad.data.sign()
        X_adv.data = Variable(X_adv.data + eta_0, requires_grad=True)
        eta_0 = torch.clamp(X_adv.data- agent_inputs.data, -epsilon, epsilon)
        X_adv.data = agent_inputs.data + eta_0
    return X_adv.cpu().data.numpy()

# def fgsm(model, batch, actions, opt, attack_config, t, t_env, hidden_states,verbose=False,  env_id=""):
#     loss_func = nn.MSELoss()
#     epsilon=attack_config.epsilon_ball
#     agent_inputs = model._build_inputs(batch, t)
#     X_adv = Variable(agent_inputs.data, requires_grad=True)
#     logits= model.soft(X_adv, t, test_mode=True, hidden_states = hidden_states)
#     loss = loss_func(logits, actions)
#     opt.zero_grad()
#     loss.backward(retain_graph=True)
#     eta_0 = epsilon * X_adv.grad.data.sign()
#     X_adv.data = Variable(X_adv.data + eta_0, requires_grad=True)
#     eta_0 = torch.clamp(X_adv.data - agent_inputs.data, -epsilon, epsilon)
#     X_adv.data = agent_inputs.data + eta_0
#     return X_adv.cpu().data.numpy()

def fgsm(model, batch, actions, opt, attack_config, t, t_env, hidden_states, verbose=False, env_id=""):
    epsilon = attack_config.epsilon_ball
    original_state = model._build_inputs(batch, t)
    s_adv = original_state.clone().detach().requires_grad_(True)
    perturbed_action = model.soft(s_adv, t, test_mode=True, hidden_states=hidden_states)
    loss_func = nn.MSELoss()
    #loss = -torch.sum(perturbed_action * actions)    #173,168,173,173,174
    loss=loss_func(perturbed_action , actions)    #171,171,178,181,182,179
    #loss = torch.sum(perturbed_action * actions)    #182,176,173,180,174
    perturbed_action = model.ac(s_adv, t, test_mode=True, hidden_states=hidden_states)
    #loss = -torch.sum(perturbed_action**2)    #174,167,167,175,173,168
    #loss = torch.sum(perturbed_action**2)    #178,174,177,177,169,180
    #loss = -torch.sum(perturbed_action)    #170,177,172,
    opt.zero_grad()
    if s_adv.grad is not None:
        s_adv.grad.data.zero_()
    loss.backward(retain_graph=True)
    gradient_sign = s_adv.grad.data.sign()
    perturbation = epsilon * gradient_sign
    s_prime_unclipped = original_state + perturbation
    s_prime = torch.clamp(s_prime_unclipped, original_state - epsilon, original_state + epsilon)
    return s_prime.detach().cpu().numpy()

def SGLD(model, batch, actions, opt, attack_config, t, t_env, hidden_states,verbose=False,  env_id=""):
    # loss_func = nn.CrossEntropyLoss()
    loss_func = nn.MSELoss() # pp

    # loss_func = nn.L1Loss()
    epsilon=attack_config.epsilon_ball
    agent_inputs = model._build_inputs(batch, t)
    # print(agent_inputs)
    learning_rate = 0.01
    noise_variance = 0.1
    num_samples = attack_config.attack_niters
    alpha = 1
    step_size = epsilon / num_samples
    X_adv = Variable(agent_inputs.data, requires_grad=True)
    optimizer = optim.SGD([X_adv], lr=learning_rate) # model 有待商榷 model.parameters()
    # optimizer.param_groups[0]['params'][0].data += noise_variance * torch.randn(1, 1)

    for sample in range(num_samples):
        optimizer.zero_grad()
        logits= model.soft(X_adv, t, test_mode=True, hidden_states = hidden_states)
        loss = alpha*loss_func(logits, actions) #+ (1-alpha) * loss_func(logits, tar_actions)
        loss.backward(retain_graph=True)
    
        # Add noise to gradients and perform a gradient step
        # for param in X_adv.parameters():
        #     if param.requires_grad:
        #         param.grad += noise_variance * torch.randn_like(param.grad)
        # optimizer.step()
        eta_0 = step_size * X_adv.grad.data.sign()
        X_adv.data = Variable(X_adv.data + eta_0, requires_grad=True)
        eta_0 = torch.clamp(X_adv.data- agent_inputs.data, -epsilon, epsilon)
        X_adv.data = agent_inputs.data + eta_0
    
    # print(X_adv - agent_inputs)
    # aaa
    return X_adv.cpu().data.numpy()

def rand_nosie(model, batch, actions, opt, attack_config, t, t_env, hidden_states,verbose=False,  env_id=""):
    #控制噪声大小，默认0.02
    epsilon=attack_config.epsilon_ball
    #
    agent_inputs = model._build_inputs(batch, t)
    device = agent_inputs.device
    # X_adv = Variable(agent_inputs.data, requires_grad=True)
    X_adv = agent_inputs.clone().detach().to(device)
    X_adv.requires_grad = True
    eta_0 = 2 * epsilon * torch.rand(agent_inputs.size()) - epsilon
    eta_0 = eta_0.to(device)
    #print("eta_0",eta_0)

    #print("X_adv.data1:",X_adv.data)

    X_adv.data = Variable(X_adv.data + eta_0, requires_grad=True)

    #print("X_adv.data2:",X_adv.data)

    eta_0 = torch.clamp(X_adv.data- agent_inputs.data, -epsilon, epsilon)
    X_adv.data = agent_inputs.data + eta_0
    #print("X_adv.data3:",X_adv.data)
    #print("eta_0:",eta_0)
    # print(X_adv - X)
    return X_adv.cpu().data.numpy()

def none_attack(model, batch, actions, opt, attack_config, t, t_env, hidden_states,verbose=False,  env_id=""):
    #控制噪声大小，默认0.02
    agent_inputs = model._build_inputs(batch, t)
    device = agent_inputs.device
    X_adv = agent_inputs.clone().detach().to(device)
    X_adv.requires_grad = True
    return X_adv.cpu().data.numpy()

def attack_gd(model, batch, actions, opt, attack_config, t, t_env, hidden_states,loss_func=nn.CrossEntropyLoss()):

    # print("model:",model)
    # print("batch:",batch)
    # print("actions:",actions)
    # print("opt:",opt)
    # print("attack_config:",attack_config)
    #if t%100==0:
    #    print("t:",t)
    # print("t_env:",t_env)
    # print("hidden_states:",hidden_states)
    
    method = attack_config.attack_method
    verbose = attack_config.verbose

    # y = model.soft(obs=X1, agents_available_actions=available_batch)
    if method == 'fgsm':
        atk = fgsm
    elif method == 'pgd':
        atk = pgd
    elif method == 'pgd_s':
        atk = pgd_s
    elif method == 'sgld':
        atk = SGLD
    elif method =='rand_nosie':
        atk = rand_nosie
    else:
        atk = none_attack
    adv_X = atk(model, batch, actions, opt, attack_config, t, t_env, hidden_states,verbose=verbose)
    return adv_X
