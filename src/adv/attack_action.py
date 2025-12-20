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

# def pgd(model, batch, agent_inputs ,actions, learner, mix_value_true, t, critic_hidden_states,verbose=False,  env_id=""):
#     loss_func = nn.MSELoss()
#     epsilon=1
#     # agent_inputs = model._build_inputs(batch, t)
#     X_adv = Variable(actions.data, requires_grad=True)
#     # print(agent_inputs)
#     step_size = epsilon / 20
    
#     X_adv = Variable(agent_inputs.data, requires_grad=True)
    
#     noise_0 = 2 * epsilon * torch.rand(actions.size()) - epsilon
#     X_adv = actions.data + noise_0     
#     noise_0 = torch.clamp(X_adv.data- actions.data, -epsilon, epsilon)
#     X_adv = actions.data + noise_0

#     X_adv = Variable(X_adv, requires_grad=True)

#     for i in range(20):
#         logits,_= learner.critic(agent_inputs, X_adv.squeeze(), critic_hidden_states)
#         mix_value = learner.mixer(logits.view(batch.batch_size, -1, 1), batch["state"][:, t:t + 1])
#         pg_loss = -mix_value.mean()
#         learner.agent_optimiser.zero_grad()
#         pg_loss.backward(retain_graph=True)
#         eta_0 = epsilon * X_adv.grad.data.sign()
#         X_adv.data = Variable(X_adv.data + eta_0, requires_grad=True)
#         X_adv.data = torch.clamp(X_adv.data, -epsilon, epsilon)
#         # X_adv.data = actions.data + eta_0
#     return X_adv#.cpu().data.numpy()


# def fgsm(model, batch, agent_inputs ,actions, learner, mix_value_true, t, critic_hidden_states,verbose=False,  env_id=""):
#     # loss_func = nn.CrossEntropyLoss()
#     loss_func = nn.MSELoss()
#     # loss_func = nn.L1Loss()
#     epsilon=1
#     # agent_inputs = model._build_inputs(batch, t)
#     # print(agent_inputs)

#     X_adv = Variable(actions.data, requires_grad=True)
#     # print(X_adv.grad)
#     logits,_= learner.critic(agent_inputs, X_adv.squeeze(), critic_hidden_states)
#     mix_value = learner.mixer(logits.view(batch.batch_size, -1, 1), batch["state"][:, t:t + 1])
#     pg_loss = -mix_value.mean() #+ (pi**2).mean() * 1e-3
#     learner.agent_optimiser.zero_grad()
#     # print(pg_loss)
#     pg_loss.backward(retain_graph=True)

#     eta_0 = epsilon * X_adv.grad.data.sign()
#     X_adv.data = Variable(X_adv.data + eta_0, requires_grad=True)

#     eta_0 = torch.clamp(X_adv.data - actions.data, -epsilon, epsilon)
#     X_adv.data = actions.data + eta_0
#     # print(X_adv)
#     # print(actions)
#     return X_adv#.cpu().data.numpy()

# def SGLD(model, batch, actions, opt, attack_config, t, t_env, hidden_states,verbose=False,  env_id=""):
#     # loss_func = nn.CrossEntropyLoss()
#     loss_func = nn.MSELoss() # pp

#     # loss_func = nn.L1Loss()
#     epsilon=attack_config.epsilon_ball
#     agent_inputs = model._build_inputs(batch, t)
#     # print(agent_inputs)
#     learning_rate = 0.01
#     noise_variance = 0.1
#     num_samples = attack_config.attack_niters
#     alpha = 1
#     step_size = epsilon / num_samples
#     X_adv = Variable(agent_inputs.data, requires_grad=True)
#     optimizer = optim.SGD([X_adv], lr=learning_rate) # model 有待商榷 model.parameters()
#     # optimizer.param_groups[0]['params'][0].data += noise_variance * torch.randn(1, 1)

#     for sample in range(num_samples):
#         optimizer.zero_grad()
#         logits= model.soft(X_adv, t, test_mode=True, hidden_states = hidden_states)
#         loss = alpha*loss_func(logits, actions) #+ (1-alpha) * loss_func(logits, tar_actions)
#         loss.backward(retain_graph=True)
    
#         # Add noise to gradients and perform a gradient step
#         # for param in X_adv.parameters():
#         #     if param.requires_grad:
#         #         param.grad += noise_variance * torch.randn_like(param.grad)
#         # optimizer.step()
#         eta_0 = step_size * X_adv.grad.data#.sign()
#         X_adv.data = Variable(X_adv.data + eta_0, requires_grad=True)
#         eta_0 = torch.clamp(X_adv.data- agent_inputs.data, -epsilon, epsilon)
#         X_adv.data = agent_inputs.data + eta_0
    
#     # print(X_adv - agent_inputs)
#     # aaa
#     return X_adv.cpu().data.numpy()

# def rand_nosie(model, batch, actions, opt, attack_config, t, t_env, hidden_states,verbose=False,  env_id=""):
#     epsilon=attack_config.epsilon_ball
#     agent_inputs = model._build_inputs(batch, t)
#     device = agent_inputs.device
#     # X_adv = Variable(agent_inputs.data, requires_grad=True)
#     X_adv = agent_inputs.clone().detach().to(device)
#     X_adv.requires_grad = True
#     eta_0 = 2 * epsilon * torch.rand(agent_inputs.size()) - epsilon
#     eta_0 = eta_0.to(device)
#     X_adv.data = Variable(X_adv.data + eta_0, requires_grad=True)

#     eta_0 = torch.clamp(X_adv.data- agent_inputs.data, -epsilon, epsilon)
#     X_adv.data = agent_inputs.data + eta_0
#     # print(X_adv - X)
#     return X_adv.cpu().data.numpy()


# def attack_action(model, batch, agent_input, actions, learner, mix_value_true, critic_hidden_states, attack_config, t, loss_func=nn.CrossEntropyLoss()):

#     method = attack_config.attack_target_method
#     verbose = attack_config.verbose

#     # y = model.soft(obs=X1, agents_available_actions=available_batch)
#     # if method == 'fgsm':
#     atk = pgd

#     adv_X = atk(model, batch, agent_input, actions, learner, mix_value_true, t, critic_hidden_states,verbose=False,  env_id="")
#     return adv_X


def rand_nosie(model, batch, actions, learner, attack_config, t):
    epsilon = attack_config.epsilon_action
    #device = actions.device
    # 生成与 actions 形状相同的扰动
    eta_0 = 2 * epsilon * torch.rand_like(actions) - epsilon
    eta_0 = eta_0.to(device)

    # 对 actions 进行扰动
    actions_adv = actions + eta_0

    return actions_adv

def attack_action(model, batch, actions, learner, attack_config, t):

    method = attack_config.attack_target_method
    verbose = attack_config.verbose

    # y = model.soft(obs=X1, agents_available_actions=available_batch)
    if method == 'fgsm':
        atk = attack_fgsm_action
    elif method == 'pgd':
        atk = attack_pgd_action_only
    elif method == 'sgld':
        atk = attack_sgld_action_only
    elif method == 'rand_nosie':
        atk = rand_nosie
    else:
        return actions

    adv_Y = atk(model, batch, actions, learner, attack_config, t)
    return adv_Y

def attack_first_action(model, batch, actions, learner, attack_config, t):
    num_attack_iterations = 10
    agent_inputs = learner._build_inputs(batch, t)
    initial_critic_hidden_states = learner.critic.init_hidden(batch.batch_size)
    min_mix_value = float('inf')
    best_adv_actions = actions
    epsilon=attack_config.epsilon_ball

    for i in range(num_attack_iterations):
    # 复制 actions，作为新的候选对抗动作
        adv_actions = actions.clone().detach().requires_grad_(False) # 确保不影响原始 actions 的梯度
        #print("adv_actions1",adv_actions)

        # 生成随机扰动，只针对第一个 agent 的第一个动作维度
        eta_0 = 2 * epsilon * torch.rand_like(adv_actions[:, 0]) - epsilon # 形状为 (batch_size, 1, 1)
        eta_0 = eta_0.to(device)
        #print("eta_0",eta_0)

        # 添加扰动到候选对抗动作的第一个 agent 的第一个动作维度
        adv_actions[:, 0] += eta_0

        #print("eta_0",eta_0)
        #print("adv_actions2",adv_actions)

        # Clamp 扰动范围 (可选，如果需要限制扰动大小)
        # adv_actions = torch.clamp(adv_actions, actions - epsilon, actions + epsilon) # 需要调整 clamp 的方式，因为只修改了部分动作

        critic_out_adv, _ = learner.critic(agent_inputs, adv_actions.squeeze().detach(), initial_critic_hidden_states)
        mix_value_adv = critic_out_adv[0, 0]  # 获取第一个价值
        #print("mix_value_adv3",mix_value_adv)
        current_mix_value = mix_value_adv.item()

        if current_mix_value < min_mix_value:
            min_mix_value = current_mix_value
            #print(i,min_mix_value)
            best_adv_actions = adv_actions

    # 使用 best_adv_actions 作为最终的对抗动作
    return best_adv_actions

def attack_all_action(model, batch, actions, learner, attack_config, t):
    num_attack_iterations = 100
    agent_inputs = learner._build_inputs(batch, t)
    initial_critic_hidden_states = learner.critic.init_hidden(batch.batch_size)
    min_mix_value = float('inf')
    best_adv_actions = actions
    epsilon=attack_config.epsilon_ball

    for i in range(num_attack_iterations):
    # 复制 actions，作为新的候选对抗动作
        adv_actions = actions.clone().detach().requires_grad_(False) # 确保不影响原始 actions 的梯度
        #print("adv_actions1",adv_actions)

        # 生成随机扰动，只针对第一个 agent 的第一个动作维度
        eta_0 = 2 * epsilon * torch.rand_like(adv_actions) - epsilon # 形状为 (batch_size, 1, 1)
        eta_0 = eta_0.to(device)
        #print("eta_0",eta_0)

        # 添加扰动到候选对抗动作的第一个 agent 的第一个动作维度
        adv_actions += eta_0

        #print("eta_0",eta_0)
        #print("adv_actions2",adv_actions)

        # Clamp 扰动范围 (可选，如果需要限制扰动大小)
        # adv_actions = torch.clamp(adv_actions, actions - epsilon, actions + epsilon) # 需要调整 clamp 的方式，因为只修改了部分动作

        critic_out_adv, _ = learner.critic(agent_inputs, adv_actions.squeeze().detach(), initial_critic_hidden_states)
        mix_value_adv = learner.mixer(critic_out_adv.view(batch.batch_size, -1, 1), batch["state"][:, t:t + 1])
        current_mix_value = mix_value_adv.sum().item()
        #print("mix_value_adv3",mix_value_adv)

        if current_mix_value < min_mix_value:
            min_mix_value = current_mix_value
            #print(i,min_mix_value)
            best_adv_actions = adv_actions

    # 使用 best_adv_actions 作为最终的对抗动作
    return best_adv_actions

def attack_fgsm_action(model, batch, actions, learner, attack_config, t):
    agent_inputs = learner._build_inputs(batch, t)
    initial_critic_hidden_states = learner.critic.init_hidden(batch.batch_size)
    agent_inputs.requires_grad_(True)
    actions.requires_grad_(True)
    critic_out_adv, _ = learner.critic(agent_inputs, actions.squeeze(), initial_critic_hidden_states)
    agent_inputs.grad = None
    actions.grad = None
    mix_value_adv = learner.mixer(critic_out_adv.view(batch.batch_size, -1, 1), batch["state"][:, t:t + 1])
    loss = -mix_value_adv.sum()
    loss.backward()
    grad_adv_actions = actions.grad

    epsilon = attack_config.epsilon_action
 
    original_actions = actions.detach().clone()
    actions.requires_grad_(False)
    actions.grad = None
    if grad_adv_actions is not None:
        perturbed_adv_actions = original_actions + epsilon * grad_adv_actions.sign()
    else:
        perturbed_adv_actions = original_actions

    #print("agent_inputs1",agent_inputs)
    #print("grad_agent_inputs2",grad_agent_inputs)
    #print("perturbed_agent_inputs3",perturbed_agent_inputs)

    # print("actions4",actions)
    # print("grad_adv_actions5",grad_adv_actions)
    # print("perturbed_adv_actions6",perturbed_adv_actions)

    final_perturbed_actions = perturbed_adv_actions.detach().requires_grad_(False)
    return final_perturbed_actions

def attack_pgd_action_only(model, batch, actions, learner, attack_config, t):
    epsilon = attack_config.epsilon_action
    num_steps = attack_config.attack_niters
    step_size = epsilon / num_steps

    static_agent_inputs = learner._build_inputs(batch, t).detach().requires_grad_(True)

    original_actions = actions.detach().clone()
    perturbed_actions = original_actions.clone()
    #print("original_actions1",original_actions)

    for i in range(num_steps):
        #print(i,"perturbed_actions2",perturbed_actions)
        perturbed_actions_step = perturbed_actions.detach().requires_grad_(True)
        initial_critic_hidden_states = learner.critic.init_hidden(batch.batch_size)

        critic_out_adv, _ = learner.critic(static_agent_inputs,perturbed_actions_step,initial_critic_hidden_states)

        if attack_config.learner=="maddpg_learner":
            mix_value_adv=critic_out_adv
        else:
            mix_value_adv = learner.mixer(critic_out_adv.view(batch.batch_size, -1, 1), batch["state"][:, t:t + 1])
        #mix_value_adv = learner.mixer(critic_out_adv.view(batch.batch_size, -1, 1), batch["state"][:, t:t + 1])
        #distance = torch.norm(original_actions - perturbed_actions_step, p=2)
        #loss = (-mix_value_adv.sum()*0.01+distance*0.99)
        loss = -mix_value_adv.sum()
        #print(i,"loss",loss)
        loss.backward()
        learner.critic_optimiser.zero_grad()

        grad_adv_actions = perturbed_actions_step.grad
        #print("grad_adv_actions",grad_adv_actions)
        grad_adv_obs = static_agent_inputs.grad
        #print("grad_adv_obs",grad_adv_obs)

        with torch.no_grad():
            adv_actions_update = perturbed_actions + step_size * grad_adv_actions.sign()
            # Projection Step (L-infinity ball around original actions)
            delta_actions = torch.clamp(adv_actions_update - original_actions, -epsilon, epsilon)
            perturbed_actions = original_actions + delta_actions

    final_perturbed_actions = perturbed_actions.detach()

    #print("original_actions1",original_actions)
    #print("final_perturbed_actions2",final_perturbed_actions)
    return final_perturbed_actions

def attack_sgld_action_only(model, batch, actions, learner, attack_config, t):

    epsilon = attack_config.epsilon_action
    num_steps = attack_config.attack_niters
    step_size = epsilon / num_steps
    # SGLD introduces noise variance proportional to step size.
    # noise ~ N(0, variance=2*step_size*noise_scale) -> stddev = sqrt(2*step_size*noise_scale)
    noise_scale = 0.5
    noise_std_dev = (2.0 * step_size * noise_scale)**0.5
    #noise_std_dev=0

    static_agent_inputs = learner._build_inputs(batch, t).detach().requires_grad_(True)
    original_actions = actions.detach().clone()
    perturbed_actions = original_actions.clone()
    #print("original_actions1",original_actions)

    for i in range(num_steps):
        #print(i,"perturbed_actions",perturbed_actions)
        perturbed_actions_step = perturbed_actions.detach().requires_grad_(True)

        initial_critic_hidden_states = learner.critic.init_hidden(batch.batch_size)
        critic_out_adv, _ = learner.critic(static_agent_inputs, perturbed_actions_step, initial_critic_hidden_states)
        mix_value_adv = learner.mixer(critic_out_adv.view(batch.batch_size, -1, 1), batch["state"][:, t:t + 1])

        loss = -mix_value_adv.sum()
        learner.critic.zero_grad()
        if learner.mixer is not None:
             learner.mixer.zero_grad()
        loss.backward(retain_graph=False)
        #print(i,"loss",loss)

        grad_adv_actions = perturbed_actions_step.grad.detach()

        with torch.no_grad():
            noise = torch.randn_like(perturbed_actions) * noise_std_dev
            #print(i,"noise",noise)

            adv_actions_update = perturbed_actions + step_size * grad_adv_actions + noise

            delta_actions = torch.clamp(adv_actions_update - original_actions, -epsilon, epsilon)
            perturbed_actions = original_actions + delta_actions

    final_perturbed_actions = perturbed_actions.detach()
    #print("original_actions1",original_actions)
    #print("final_perturbed_actions2",final_perturbed_actions)

    return final_perturbed_actions