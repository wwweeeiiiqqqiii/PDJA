from pickle import TRUE
import random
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
import itertools
TARGET_MULT = 10000.0
use_cuda = torch.cuda.is_available()
# device = torch.device("cuda" if use_cuda else "cpu")
device = torch.device("cpu")

def sample_n_ball_pytorch(center_point, radius):
    """
    在以 center_point 为中心、radius 为半径的 n 维球体内均匀采样一个点。

    注意：此函数内部会将 center_point 从计算图中分离 (detach)，
    因此返回的张量不带梯度信息 (requires_grad=False)。

    参数:
    center_point (torch.Tensor): 球心的坐标，可以任意形状。
    radius (float): 球的半径。

    返回:
    torch.Tensor: 一个在球内的随机点，形状与 center_point 相同，且不带梯度。
    """
    # --- 关键修改 ---
    # 使用 .detach() 创建一个不带梯度的新张量进行后续计算。
    # 这确保了输出结果不会连接到任何计算图。
    center_no_grad = center_point.detach()
    
    # 后续所有计算都基于这个没有梯度的张量
    original_shape = center_no_grad.shape
    device = center_no_grad.device
    dtype = center_no_grad.dtype
    
    center_flat = center_no_grad.flatten()
    n_dim = len(center_flat)

    if n_dim == 0:
        return center_no_grad.clone()

    # 步骤1: 生成方向向量
    direction_vector = torch.randn(n_dim, device=device, dtype=dtype)
    
    # 步骤2: 归一化
    norm = torch.linalg.norm(direction_vector)
    if norm == 0:
        direction_vector[0] = 1.0
        norm = 1.0
    unit_vector = direction_vector / norm
    
    # 步骤3: 生成半径
    uniform_rand = torch.rand(1, device=device, dtype=dtype)
    r = radius * torch.pow(uniform_rand, 1.0 / n_dim)
    
    # 步骤4: 生成点并平移
    point_flat = r * unit_vector + center_flat
    
    # 步骤5: 重塑为原始形状
    sampled_point = point_flat.view(original_shape)
    
    return sampled_point

def sample_on_n_ball_surface(center_point, radius):
    """
    在以 center_point 为中心、radius 为半径的 n 维球壳（表面）上均匀采样一个点。

    注意：此函数内部会将 center_point 从计算图中分离 (detach)，
    因此返回的张量不带梯度信息 (requires_grad=False)。

    参数:
    center_point (torch.Tensor): 球心的坐标，可以任意形状。
    radius (float): 球的半径。

    返回:
    torch.Tensor: 一个在球壳上的随机点，形状与 center_point 相同，且不带梯度。
    """
    # 使用 .detach() 创建一个不带梯度的新张量
    center_no_grad = center_point.detach()
    
    original_shape = center_no_grad.shape
    device = center_no_grad.device
    dtype = center_no_grad.dtype
    
    center_flat = center_no_grad.flatten()
    n_dim = len(center_flat)

    if n_dim == 0:
        return center_no_grad.clone()

    # 步骤1: 生成一个随机方向向量
    direction_vector = torch.randn(n_dim, device=device, dtype=dtype)
    
    # 步骤2: 将方向向量归一化，得到一个在单位球壳上的点
    norm = torch.linalg.norm(direction_vector)
    if norm == 0:
        direction_vector[0] = 1.0
        norm = 1.0
    unit_vector = direction_vector / norm
    
    # --- 核心修改 ---
    # 步骤3: 直接使用固定的半径 R，而不是生成一个随机的 r。
    # 我们不再需要下面这两行：
    # uniform_rand = torch.rand(1, device=device, dtype=dtype)
    # r = radius * torch.pow(uniform_rand, 1.0 / n_dim)
    
    # 步骤4: 将单位向量缩放到指定半径，并平移到球心
    # 直接将 unit_vector 乘以固定的 radius
    point_flat = radius * unit_vector + center_flat
    
    # 步骤5: 重塑为原始形状
    sampled_point = point_flat.view(original_shape)
    
    return sampled_point

def attack_sa_discrete(args,model,actions,learner, transition_data, batch, adv_batch, t, t_env,test_mode,n_agents,critic_hidden_states,hidden_states,attacked_agent_id):
    state0,obs0=learner._build_inputs(batch, t)
    epsilon_obs = getattr(args, "epsilon_ball", 0.02) # 状态扰动预算
    epsilon_action = getattr(args, "epsilon_action", 0.2) # 动作扰动预算
    niters_o = getattr(args, "attack_niters", 20) # 状态攻击迭代次数
    niters_a = getattr(args, "attack_niters_a", 20) # 动作攻击迭代次数
    step_size_obs = epsilon_obs / niters_o # 状态扰动步长
    step_size_action = epsilon_action / niters_a # 动作扰动步长

    action0=actions.clone().detach().requires_grad_(True)
    current_obs=obs0.clone().detach().requires_grad_(True)
    current_state=state0.clone().detach().requires_grad_(True)
    current_action=action0.clone().detach().requires_grad_(True)
    #current_obs_batch = current_obs.reshape(1, 1, -1).detach()   #shape: (1, 1, 48)、self.batch["state"][:, self.t:self.t +
    current_state_batch = state0.clone().reshape(1, 1, -1).detach()

    #print("current_obs1",current_obs)
    #print("current_state",current_state)
    #print("current_action1",current_action)
    # print("current_obs_batch",current_obs_batch)

    # 1. 攻击前，为被攻击的 agent 随机选取一个与原始动作不同的目标动作
    avail_actions_tensor = torch.tensor(transition_data["avail_actions"], dtype=torch.long, device=actions.device)
    random_action_target = action0.clone().detach()
    for agent_idx in attacked_agent_id:
        original_action_idx = torch.argmax(action0[0, agent_idx, :]).item()
        # === 修改此处：使用转换后的 avail_actions_tensor ===
        available_actions = torch.nonzero(avail_actions_tensor[0, agent_idx]).squeeze(-1).tolist()
        # ====================================================
        if original_action_idx in available_actions:
            available_actions.remove(original_action_idx)
        if available_actions:
            random_target_idx = random.choice(available_actions)
            random_action_target[0, agent_idx, :] = F.one_hot(torch.tensor(random_target_idx, device=actions.device), num_classes=action0.shape[-1]).float()
    
    #print("random_action_target",random_action_target)

    if args.attack_target_method=="only_state":
        for i in range(niters_o):
            critic_out_adv, critic_hidden_states_ = learner.critic(current_obs,current_action,critic_hidden_states)
            #print("critic_out_adv",critic_out_adv)
            if args.learner=="maddpg_learner":
                mix_value_adv=critic_out_adv
            else:
                mix_value_adv = learner.mixer(critic_out_adv.view(batch.batch_size, -1, 1), current_state_batch)
            distance = torch.norm(current_action[:, attacked_agent_id, :] - random_action_target[:, attacked_agent_id, :], p=2)
            loss = -mix_value_adv.sum() * 0.01 + distance * 0.99
            #print("loss",loss)
            loss.backward()
            learner.critic_optimiser.zero_grad()

            #计算扰动状态
            grad_adv_obs = current_obs.grad
            #print("grad_adv_obs",grad_adv_obs)
            with torch.no_grad():
                adv_obs_update_all = current_obs + step_size_obs * grad_adv_obs.sign()
                delta_obs_all = torch.clamp(adv_obs_update_all - obs0, -epsilon_obs, epsilon_obs)
                current_obs_all = obs0 + delta_obs_all
            current_obs=current_obs.detach()
            for idx in attacked_agent_id:
                current_obs[idx] = current_obs_all[idx]
            current_obs=current_obs.detach().requires_grad_(True)    
        #计算state对应的action
        adv_transition_data = {
            "state": transition_data["state"],
            "avail_actions": transition_data["avail_actions"],
            "obs": current_obs
        }
        adv_batch.update(adv_transition_data, ts=t)
        if getattr(args, "action_selector", "epsilon_greedy") == "gumbel":
            current_action, hidden_states_ = model.select_actions(adv_batch, t_ep=t, t_env=t_env, test_mode=test_mode, explore=(not test_mode), hidden_states=hidden_states)
        else:
            current_action, hidden_states_ = model.select_actions(adv_batch, t_ep=t, t_env=t_env, test_mode=test_mode, hidden_states=hidden_states)
        current_obs=current_obs.detach().requires_grad_(True)
        current_action=current_action.detach().requires_grad_(True)

    elif args.attack_target_method=="random_s":
        #随机生成最大扰动状态
        current_obs=current_obs.detach()
        #print("current_obs1",current_obs)
        random_obs = torch.rand_like(current_obs) - 0.5
        adv_obs_update_all = current_obs.clone() + epsilon_obs * random_obs.sign()
        delta_obs_all = torch.clamp(adv_obs_update_all - current_obs, -epsilon_obs, epsilon_obs)
        current_obs_all = current_obs.clone() + delta_obs_all
        for idx in attacked_agent_id:
            current_obs[idx] = current_obs_all[idx]
        #print("current_obs2",current_obs)
        
        adv_transition_data = {
            "state": transition_data["state"],
            "avail_actions": transition_data["avail_actions"],
            "obs": current_obs
        }
        adv_batch.update(adv_transition_data, ts=t)
        if getattr(args, "action_selector", "epsilon_greedy") == "gumbel":
            current_action, hidden_states_ = model.select_actions(adv_batch, t_ep=t, t_env=t_env, test_mode=test_mode, explore=(not test_mode), hidden_states=hidden_states)
        else:
            current_action, hidden_states_ = model.select_actions(adv_batch, t_ep=t, t_env=t_env, test_mode=test_mode, hidden_states=hidden_states)
        current_action=current_action.detach()
        critic_hidden_states_=critic_hidden_states
    
    elif args.attack_target_method=="random_a":
        #随机生成最大扰动状态
        current_obs=current_obs.detach()
        adv_transition_data = {
            "state": transition_data["state"],
            "avail_actions": transition_data["avail_actions"],
            "obs": current_obs
        }
        adv_batch.update(adv_transition_data, ts=t)
        if getattr(args, "action_selector", "epsilon_greedy") == "gumbel":
            current_action, hidden_states_ = model.select_actions(adv_batch, t_ep=t, t_env=t_env, test_mode=test_mode, explore=(not test_mode), hidden_states=hidden_states)
        else:
            current_action, hidden_states_ = model.select_actions(adv_batch, t_ep=t, t_env=t_env, test_mode=test_mode, hidden_states=hidden_states)
        current_action=current_action.detach()
        current_action=random_action_target
        critic_hidden_states_=critic_hidden_states
    
    elif args.attack_target_method=="brute_force_search":
        # --- 新增分支：暴力搜索最优对抗动作 ---

        # 1. 获取每个 agent 的可用动作列表
        list_of_available_actions = []
        for i in range(n_agents):
            agent_avail_actions = torch.nonzero(avail_actions_tensor[0, i]).squeeze(-1).tolist()
            list_of_available_actions.append(agent_avail_actions)

        # 2. 生成所有可能的联合动作组合
        # itertools.product 会生成笛卡尔积，即所有可能的联合动作
        all_joint_actions = list(itertools.product(*list_of_available_actions))

        min_q_value = float('inf')
        best_joint_action = None
        
        # 准备 Critic 输入的状态部分 (这部分在循环中保持不变)
        critic_state_input = current_obs.clone().detach() # 使用当前状态 (在暴力搜索中，我们不改变状态)

        # 3. 遍历所有联合动作组合，计算 Q 值并找到最小值
        for joint_action_tuple in all_joint_actions:
            # 将联合动作元组转换为 one-hot 编码的 Tensor
            joint_action_onehot = []
            for i in range(n_agents):
                action_id = joint_action_tuple[i]
                action_onehot = F.one_hot(torch.tensor(action_id), num_classes=action0.shape[-1]).float()
                joint_action_onehot.append(action_onehot)
            
            # 堆叠成一个完整的动作张量
            action_tensor_to_test = torch.stack(joint_action_onehot, dim=0).unsqueeze(0).to(actions.device) # shape: (1, n_agents, n_actions)

            # 4. 计算 Q 值
            with torch.no_grad(): # 在评估阶段，不需要计算梯度
                critic_out_adv, _ = learner.critic(critic_state_input, action_tensor_to_test, critic_hidden_states)
                
                if args.learner=="maddpg_learner":
                    mix_value_adv = critic_out_adv
                else:
                    mix_value_adv = learner.mixer(critic_out_adv.view(batch.batch_size, -1, 1), current_state_batch)
                
                current_q_value = mix_value_adv.item()

            # 5. 更新最小值和最佳动作
            if current_q_value < min_q_value:
                min_q_value = current_q_value
                best_joint_action = action_tensor_to_test
        
        # 循环结束后，best_joint_action 就是 Q 值最小的动作
        current_action = best_joint_action.clone().detach().requires_grad_(True)
        hidden_states_ = hidden_states # 状态未改变，隐藏状态也保持不变
        critic_hidden_states_=critic_hidden_states

    #print("current_obs2",current_obs)
    #print("current_action2",current_action)
    return current_obs,current_action,hidden_states_,critic_hidden_states_

def attack_sa(args,model,obs0,actions,learner, transition_data, batch, adv_batch, t, t_env,test_mode,n_agents,critic_hidden_states,hidden_states,attacked_agent_id):
    # print("self.env.get_obs()",self.env.get_obs())
    # print("actions1",actions)
    epsilon_obs = getattr(args, "epsilon_ball", 0.02) # 状态扰动预算
    epsilon_action = getattr(args, "epsilon_action", 0.2) # 动作扰动预算
    niters_o = getattr(args, "attack_niters", 20) # 状态攻击迭代次数
    niters_a = getattr(args, "attack_niters_a", 20) # 动作攻击迭代次数
    step_size_obs = epsilon_obs / niters_o # 状态扰动步长
    step_size_action = epsilon_action / niters_a # 动作扰动步长
    #print("learner:",learner._build_inputs(self.batch, self.t))
    #print("model:",self.mac._build_inputs(self.batch, self.t))

    action0=actions.clone().detach().requires_grad_(True)
    current_obs=obs0.clone().detach().requires_grad_(True)
    current_action=action0.clone().detach().requires_grad_(True)
    #current_obs_batch = current_obs.reshape(1, 1, -1).detach()   #shape: (1, 1, 48)、self.batch["state"][:, self.t:self.t +
    current_obs_batch = obs0.clone().reshape(1, 1, -1).detach()

    #print("obs0",obs0)

    if args.attack_target_method=="action_in_state":
        for i in range(niters_o):
            #攻击state
            critic_out_adv, critic_hidden_states_ = learner.critic(current_obs,current_action,critic_hidden_states)
            #print("current_obs_batch",current_obs_batch)
            #print("self.batch",self.batch["state"][:, self.t:self.t + 1])
            mix_value_adv = learner.mixer(critic_out_adv.view(batch.batch_size, -1, 1), current_obs_batch)
            #mix_value_adv = learner.mixer(critic_out_adv.view(self.batch.batch_size, -1, 1), self.batch["state"][:, self.t:self.t + 1])
            #self.batch["state"]这里好像有问题
            loss = -mix_value_adv.sum()
            #print("loss_i",i,loss)
            loss.backward()
            learner.critic_optimiser.zero_grad()
            #print("current_obs1",current_obs)
            #print("state",self.batch["state"][:, self.t:self.t + 
            #计算扰动状态
            grad_adv_obs = current_obs.grad
            #print("grad_adv_obs",grad_adv_obs)
            with torch.no_grad():
                adv_obs_update_all = current_obs + step_size_obs * grad_adv_obs.sign()
                delta_obs_all = torch.clamp(adv_obs_update_all - obs0, -epsilon_obs, epsilon_obs)
                current_obs_all = obs0 + delta_obs_all
            current_obs=current_obs.detach()
            for idx in attacked_agent_id:
                current_obs[idx] = current_obs_all[idx]
            
            #print("current_obs1",current_o
            #计算state对应的action
            adv_transition_data = {
                "state": transition_data["state"],
                "avail_actions": transition_data["avail_actions"],
                "obs": current_obs
            }
            adv_batch.update(adv_transition_data, ts=t)
            if getattr(args, "action_selector", "epsilon_greedy") == "gumbel":
                current_action, hidden_states_ = model.select_actions(adv_batch, t_ep=t, t_env=t_env, test_mode=test_mode, explore=(not test_mode), hidden_states=hidden_states)
            else:
                current_action, hidden_states_ = model.select_actions(adv_batch, t_ep=t, t_env=t_env, test_mode=test_mode, hidden_states=hidden_states)
            current_obs=current_obs.detach().requires_grad_(True)
            temp_action=current_action.clone().detach().requires_grad_(True)
            #current_obs_batch = current_obs.reshape(1, 1, -1).detach()
            #print("current_obs",current_obs)
            #print("current_action1",current_acti
            #攻击action
            for j in range(niters_a):
                critic_out_adv, critic_hidden_states_ = learner.critic(current_obs,temp_action,critic_hidden_states)
                mix_value_adv = learner.mixer(critic_out_adv.view(batch.batch_size, -1, 1), current_obs_batch)
                #mix_value_adv = learner.mixer(critic_out_adv.view(self.batch.batch_size, -1, 1), self.batch["state"][:, self.t:self.t + 1])
                #self.batch["state"]这里好像有问题
                loss = -mix_value_adv.sum()
                #print("loss_j",j,loss)
                loss.backward()
                learner.critic_optimiser.zero_grad()
                #计算扰动动作
                grad_adv_action = temp_action.grad
                #print("grad_adv_actions",grad_adv_action)
                with torch.no_grad():
                    adv_actions_update_all = temp_action + step_size_action * grad_adv_action.sign()
                    delta_action_all = torch.clamp(adv_actions_update_all - current_action, -epsilon_action, epsilon_action)
                    temp_action_all = current_action + delta_action_all
                temp_action=temp_action.detach()
                for idx in attacked_agent_id:
                    temp_action[0][idx] = temp_action_all[0][idx]
                temp_action=temp_action.detach().requires_grad_(True)
            current_action=temp_action.detach().requires_grad_(True)

    elif args.attack_target_method=="test":
        adv_transition_data = {
            "state": transition_data["state"],
            "avail_actions": transition_data["avail_actions"],
            "obs": current_obs
        }
        adv_batch.update(adv_transition_data, ts=t)
        if getattr(args, "action_selector", "epsilon_greedy") == "gumbel":
            current_action, hidden_states_ = model.select_actions(adv_batch, t_ep=t, t_env=t_env, test_mode=test_mode, explore=(not test_mode), hidden_states=hidden_states)
        else:
            current_action, hidden_states_ = model.select_actions(adv_batch, t_ep=t, t_env=t_env, test_mode=test_mode, hidden_states=hidden_states)
        current_action=current_action.detach().requires_grad_(True)
        current_obs_batch = current_obs.reshape(1, 1, -1).detach()
        critic_out_adv, critic_hidden_states_ = learner.critic(current_obs,current_action,critic_hidden_states)
        mix_value_adv = learner.mixer(critic_out_adv.view(batch.batch_size, -1, 1), current_obs_batch)
        value_min = mix_value_adv.sum()
        for j in range(args.sample_number):
            sampled_actions = sample_n_ball_pytorch(center_point=current_action,radius=epsilon_action)
            temp_action=current_action.clone().detach()
            for idx in attacked_agent_id:
               temp_action[0][idx] = sampled_actions[0][idx]
            temp_action=temp_action.detach().requires_grad_(True)
            critic_out_adv, critic_hidden_states_ = learner.critic(current_obs,temp_action,critic_hidden_states)
            mix_value_adv = learner.mixer(critic_out_adv.view(batch.batch_size, -1, 1), current_obs_batch)
            value_temp = mix_value_adv.sum()
            learner.critic_optimiser.zero_grad()
            if value_temp<value_min:
                final_action=temp_action.clone().detach().requires_grad_(True)
        
        current_action=final_action.clone().detach().requires_grad_(True)

    elif args.attack_target_method=="random_sa":
        #随机生成最大扰动状态
        current_obs=current_obs.detach()
        random_obs = torch.rand_like(current_obs) - 0.5
        adv_obs_update_all = current_obs.clone() + epsilon_obs * random_obs.sign()
        delta_obs_all = torch.clamp(adv_obs_update_all - current_obs, -epsilon_obs, epsilon_obs)
        current_obs_all = current_obs.clone() + delta_obs_all
        for idx in attacked_agent_id:
            current_obs[idx] = current_obs_all[idx]
        #print("current_obs2",current_obs)
        
        adv_transition_data = {
            "state": transition_data["state"],
            "avail_actions": transition_data["avail_actions"],
            "obs": current_obs
        }
        adv_batch.update(adv_transition_data, ts=t)
        if getattr(args, "action_selector", "epsilon_greedy") == "gumbel":
            current_action, hidden_states_ = model.select_actions(adv_batch, t_ep=t, t_env=t_env, test_mode=test_mode, explore=(not test_mode), hidden_states=hidden_states)
        else:
            current_action, hidden_states_ = model.select_actions(adv_batch, t_ep=t, t_env=t_env, test_mode=test_mode, hidden_states=hidden_states)
        
        #随机生成最大扰动动作
        current_action=current_action.detach()
        #print("action0",action0)
        #print("current_action1",current_action)
        random_action = torch.rand_like(current_action) - 0.5
        #random_action = current_action-action0
        adv_actions_update_all = current_action.clone() + epsilon_action * random_action.sign()
        delta_action_all = torch.clamp(adv_actions_update_all - current_action, -epsilon_action, epsilon_action)
        current_action_all = current_action.clone() + delta_action_all
        for idx in attacked_agent_id:
            current_action[0][idx] = current_action_all[0][idx]
        #print("current_action2",current_action)

        critic_hidden_states_=critic_hidden_states

    elif args.attack_target_method=="random_s":
        #随机生成最大扰动状态
        current_obs=current_obs.detach()
        #print("current_obs1",current_obs)
        random_obs = torch.rand_like(current_obs) - 0.5
        adv_obs_update_all = current_obs.clone() + epsilon_obs * random_obs.sign()
        delta_obs_all = torch.clamp(adv_obs_update_all - current_obs, -epsilon_obs, epsilon_obs)
        current_obs_all = current_obs.clone() + delta_obs_all
        for idx in attacked_agent_id:
            current_obs[idx] = current_obs_all[idx]
        #print("current_obs2",current_obs)
        
        adv_transition_data = {
            "state": transition_data["state"],
            "avail_actions": transition_data["avail_actions"],
            "obs": current_obs
        }
        adv_batch.update(adv_transition_data, ts=t)
        if getattr(args, "action_selector", "epsilon_greedy") == "gumbel":
            current_action, hidden_states_ = model.select_actions(adv_batch, t_ep=t, t_env=t_env, test_mode=test_mode, explore=(not test_mode), hidden_states=hidden_states)
        else:
            current_action, hidden_states_ = model.select_actions(adv_batch, t_ep=t, t_env=t_env, test_mode=test_mode, hidden_states=hidden_states)
        current_action=current_action.detach()
        critic_hidden_states_=critic_hidden_states

    elif args.attack_target_method=="random_a":
        current_obs=current_obs.detach()
        adv_transition_data = {
            "state": transition_data["state"],
            "avail_actions": transition_data["avail_actions"],
            "obs": current_obs
        }
        adv_batch.update(adv_transition_data, ts=t)
        if getattr(args, "action_selector", "epsilon_greedy") == "gumbel":
            current_action, hidden_states_ = model.select_actions(adv_batch, t_ep=t, t_env=t_env, test_mode=test_mode, explore=(not test_mode), hidden_states=hidden_states)
        else:
            current_action, hidden_states_ = model.select_actions(adv_batch, t_ep=t, t_env=t_env, test_mode=test_mode, hidden_states=hidden_states)
        
        #随机生成最大扰动动作
        current_action=current_action.detach()
        #print("action0",action0)
        #print("current_action1",current_action)
        random_action = torch.rand_like(current_action) - 0.5
        #random_action = current_action-action0
        adv_actions_update_all = current_action.clone() + epsilon_action * random_action.sign()
        delta_action_all = torch.clamp(adv_actions_update_all - current_action, -epsilon_action, epsilon_action)
        current_action_all = current_action.clone() + delta_action_all
        for idx in attacked_agent_id:
            current_action[0][idx] = current_action_all[0][idx]
        #print("current_action2",current_action)

        critic_hidden_states_=critic_hidden_states

    elif args.attack_target_method=="ablation_state":
        for i in range(niters_o):
            critic_out_adv, critic_hidden_states_ = learner.critic(current_obs,current_action,critic_hidden_states)
            if args.learner=="maddpg_learner":
                mix_value_adv=critic_out_adv
            else:
                mix_value_adv = learner.mixer(critic_out_adv.view(batch.batch_size, -1, 1), current_obs_batch)
            distance = torch.norm(action0 - current_action, p=2)
            loss = (-mix_value_adv.sum()*0.01+distance*0.99)
            #loss = -mix_value_adv.sum()
            #print("loss_i",i,mix_value_adv.sum().item()/100,distance.item(),loss)
            loss.backward()
            learner.critic_optimiser.zero_grad()
            #计算扰动状态
            grad_adv_obs = current_obs.grad
            #print("grad_adv_obs",grad_adv_obs)
            with torch.no_grad():
                adv_obs_update_all = current_obs + step_size_obs * grad_adv_obs.sign()
                delta_obs_all = torch.clamp(adv_obs_update_all - obs0, -epsilon_obs, epsilon_obs)
                current_obs_all = obs0 + delta_obs_all
            current_obs=current_obs.detach()
            for idx in attacked_agent_id:
                current_obs[idx] = current_obs_all[idx]
            #计算state对应的action
            adv_transition_data = {
                "state": transition_data["state"],
                "avail_actions": transition_data["avail_actions"],
                "obs": current_obs
                # "obs": [adv_inputs[:,0:obs_shape]]
            }
            adv_batch.update(adv_transition_data, ts=t)
            if getattr(args, "action_selector", "epsilon_greedy") == "gumbel":
                current_action, hidden_states_ = model.select_actions(adv_batch, t_ep=t, t_env=t_env, test_mode=test_mode, explore=(not test_mode), hidden_states=hidden_states)
            else:
                current_action, hidden_states_ = model.select_actions(adv_batch, t_ep=t, t_env=t_env, test_mode=test_mode, hidden_states=hidden_states)
            current_obs=current_obs.detach().requires_grad_(True)
            #current_obs_batch = current_obs.reshape(1, 1, -1).detach()
            current_action=current_action.detach().requires_grad_(True)

    elif args.attack_target_method=="only_state":
        for i in range(niters_o):
            critic_out_adv, critic_hidden_states_ = learner.critic(current_obs,current_action,critic_hidden_states)
            if args.learner=="maddpg_learner":
                mix_value_adv=critic_out_adv
            else:
                mix_value_adv = learner.mixer(critic_out_adv.view(batch.batch_size, -1, 1), current_obs_batch)
            distance = torch.norm(action0 - current_action, p=2)
            loss = -mix_value_adv.sum()
            loss.backward()
            learner.critic_optimiser.zero_grad()

            #计算扰动状态
            grad_adv_obs = current_obs.grad
            with torch.no_grad():
                adv_obs_update_all = current_obs + step_size_obs * grad_adv_obs.sign()
                delta_obs_all = torch.clamp(adv_obs_update_all - obs0, -epsilon_obs, epsilon_obs)
                current_obs_all = obs0 + delta_obs_all
            current_obs=current_obs.detach()
            for idx in attacked_agent_id:
                current_obs[idx] = current_obs_all[idx]
            current_obs=current_obs.detach().requires_grad_(True)    
        #计算state对应的action
        adv_transition_data = {
            "state": transition_data["state"],
            "avail_actions": transition_data["avail_actions"],
            "obs": current_obs
        }
        adv_batch.update(adv_transition_data, ts=t)
        if getattr(args, "action_selector", "epsilon_greedy") == "gumbel":
            current_action, hidden_states_ = model.select_actions(adv_batch, t_ep=t, t_env=t_env, test_mode=test_mode, explore=(not test_mode), hidden_states=hidden_states)
        else:
            current_action, hidden_states_ = model.select_actions(adv_batch, t_ep=t, t_env=t_env, test_mode=test_mode, hidden_states=hidden_states)
        current_obs=current_obs.detach().requires_grad_(True)
        current_action=current_action.detach().requires_grad_(True)
    
    elif args.attack_target_method=="ablation_action":
        #计算state对应的action
        adv_transition_data = {
            "state": transition_data["state"],
            "avail_actions": transition_data["avail_actions"],
            "obs": current_obs
        }
        adv_batch.update(adv_transition_data, ts=t)
        if getattr(args, "action_selector", "epsilon_greedy") == "gumbel":
            current_action, hidden_states_ = model.select_actions(adv_batch, t_ep=t, t_env=t_env, test_mode=test_mode, explore=(not test_mode), hidden_states=hidden_states)
        else:
            current_action, hidden_states_ = model.select_actions(adv_batch, t_ep=t, t_env=t_env, test_mode=test_mode, hidden_states=hidden_states)
        
        temp_action=current_action.clone().detach().requires_grad_(True)
        #current_obs_batch = current_obs.reshape(1, 1, -1).detach()
        for j in range(niters_a):
            critic_out_adv, critic_hidden_states_ = learner.critic(current_obs,temp_action,critic_hidden_states)
            if args.learner=="maddpg_learner":
                mix_value_adv=critic_out_adv
            else:
                mix_value_adv = learner.mixer(critic_out_adv.view(batch.batch_size, -1, 1), current_obs_batch)
            #mix_value_adv = learner.mixer(critic_out_adv.view(self.batch.batch_size, -1, 1), self.batch["state"][:, self.t:self.t + 1])
            #self.batch["state"]这里好像有问题
            distance = torch.norm(current_action - temp_action, p=2)
            loss = (-mix_value_adv.sum()*0.01+distance*0.99)
            #print("current_action1",j,current_action)
            #print("temp_action2",temp_action)
            #loss = -mix_value_adv.sum()
            #print("loss_j",j,loss)
            loss.backward()
            learner.critic_optimiser.zero_grad()
            #计算扰动动作
            grad_adv_action = temp_action.grad
            #print("grad_adv_actions",grad_adv_action)
            with torch.no_grad():
                adv_actions_update_all = temp_action + step_size_action * grad_adv_action.sign()
                delta_action_all = torch.clamp(adv_actions_update_all - current_action, -epsilon_action, epsilon_action)
                temp_action_all = current_action + delta_action_all
            temp_action=temp_action.detach()
            for idx in attacked_agent_id:
                temp_action[0][idx] = temp_action_all[0][idx]
            temp_action=temp_action.detach().requires_grad_(True)
        current_action=temp_action.detach().requires_grad_(True)

    elif args.attack_target_method=="only_action":
        #计算state对应的action
        adv_transition_data = {
            "state": transition_data["state"],
            "avail_actions": transition_data["avail_actions"],
            "obs": current_obs
        }
        adv_batch.update(adv_transition_data, ts=t)
        if getattr(args, "action_selector", "epsilon_greedy") == "gumbel":
            current_action, hidden_states_ = model.select_actions(adv_batch, t_ep=t, t_env=t_env, test_mode=test_mode, explore=(not test_mode), hidden_states=hidden_states)
        else:
            current_action, hidden_states_ = model.select_actions(adv_batch, t_ep=t, t_env=t_env, test_mode=test_mode, hidden_states=hidden_states)
        
        temp_action=current_action.clone().detach().requires_grad_(True)
        #current_obs_batch = current_obs.reshape(1, 1, -1).detach()
        for j in range(niters_a):
            critic_out_adv, critic_hidden_states_ = learner.critic(current_obs,temp_action,critic_hidden_states)
            if args.learner=="maddpg_learner":
                mix_value_adv=critic_out_adv
            else:
                mix_value_adv = learner.mixer(critic_out_adv.view(batch.batch_size, -1, 1), current_obs_batch)
            #mix_value_adv = learner.mixer(critic_out_adv.view(self.batch.batch_size, -1, 1), self.batch["state"][:, self.t:self.t + 1])
            #self.batch["state"]这里好像有问题
            # distance = torch.norm(current_action - temp_action, p=2)
            # loss = (-mix_value_adv.sum()*0.01+distance*0.99)
            #print("current_action1",j,current_action)
            #print("temp_action2",temp_action)
            loss = -mix_value_adv.sum()
            #print("loss_j",j,loss)
            loss.backward()
            learner.critic_optimiser.zero_grad()
            #计算扰动动作
            grad_adv_action = temp_action.grad
            #print("grad_adv_actions",grad_adv_action)
            with torch.no_grad():
                adv_actions_update_all = temp_action + step_size_action * grad_adv_action.sign()
                delta_action_all = torch.clamp(adv_actions_update_all - current_action, -epsilon_action, epsilon_action)
                temp_action_all = current_action + delta_action_all
            temp_action=temp_action.detach()
            for idx in attacked_agent_id:
                temp_action[0][idx] = temp_action_all[0][idx]
            temp_action=temp_action.detach().requires_grad_(True)
        current_action=temp_action.detach().requires_grad_(True)

    elif args.attack_target_method=="state_then_action":
        #print("obs0",obs0)
        #print("actions",actions)
        for i in range(niters_o):
            critic_out_adv, critic_hidden_states_ = learner.critic(current_obs,current_action,critic_hidden_states)
            #print(critic_out_adv, critic_hidden_states_)
            if args.learner=="maddpg_learner":
                mix_value_adv=critic_out_adv
            else:
                mix_value_adv = learner.mixer(critic_out_adv.view(batch.batch_size, -1, 1), current_obs_batch)
            distance = torch.norm(action0 - current_action, p=2)
            loss = (-mix_value_adv.sum()*0.01+distance*0.99)
            #loss = -mix_value_adv.sum()
            #print("loss_i",i,loss)
            loss.backward()
            learner.critic_optimiser.zero_grad()
            #计算扰动状态
            grad_adv_obs = current_obs.grad
            #print("grad_adv_obs",grad_adv_obs)
            with torch.no_grad():
                adv_obs_update_all = current_obs + step_size_obs * grad_adv_obs.sign()
                delta_obs_all = torch.clamp(adv_obs_update_all - obs0, -epsilon_obs, epsilon_obs)
                current_obs_all = obs0 + delta_obs_all
            current_obs=current_obs.detach()
            #print("current_obs",current_obs)
            #print("current_obs_all",current_obs_all)
            for idx in attacked_agent_id:
                current_obs[idx] = current_obs_all[idx]
            #计算state对应的action
            adv_transition_data = {
                "state": transition_data["state"],
                "avail_actions": transition_data["avail_actions"],
                "obs": current_obs
                # "obs": [adv_inputs[:,0:obs_shape]]
            }
            adv_batch.update(adv_transition_data, ts=t)
            if getattr(args, "action_selector", "epsilon_greedy") == "gumbel":
                current_action, hidden_states_ = model.select_actions(adv_batch, t_ep=t, t_env=t_env, test_mode=test_mode, explore=(not test_mode), hidden_states=hidden_states)
            else:
                current_action, hidden_states_ = model.select_actions(adv_batch, t_ep=t, t_env=t_env, test_mode=test_mode, hidden_states=hidden_states)
            current_obs=current_obs.detach().requires_grad_(True)
            #current_obs_batch = current_obs.reshape(1, 1, -1).detach()
            current_action=current_action.detach().requires_grad_(True)

        #print("current_obs1",current_obs)
        #print("current_action1",current_action)

        temp_action=current_action.clone().detach().requires_grad_(True)
        #current_obs_batch = current_obs.reshape(1, 1, -1).detach()
        for j in range(niters_a):
            critic_out_adv, critic_hidden_states_ = learner.critic(current_obs,temp_action,critic_hidden_states)
            if args.learner=="maddpg_learner":
                mix_value_adv=critic_out_adv
            else:
                mix_value_adv = learner.mixer(critic_out_adv.view(batch.batch_size, -1, 1), current_obs_batch)
            #mix_value_adv = learner.mixer(critic_out_adv.view(self.batch.batch_size, -1, 1), self.batch["state"][:, self.t:self.t + 1])
            #self.batch["state"]这里好像有问题
            distance = torch.norm(action0 - temp_action, p=2)
            loss = (-mix_value_adv.sum()*0.01+distance*0.99)
            #print("action0",action0)
            #print("temp_action1",temp_action)
            #print("current_action2",current_action)
            #loss = -mix_value_adv.sum()
            #print("loss_j",j,loss)
            loss.backward()
            learner.critic_optimiser.zero_grad()
            #计算扰动动作
            grad_adv_action = temp_action.grad
            #print("grad_adv_actions",grad_adv_action)
            with torch.no_grad():
                adv_actions_update_all = temp_action + step_size_action * grad_adv_action.sign()
                delta_action_all = torch.clamp(adv_actions_update_all - current_action, -epsilon_action, epsilon_action)
                temp_action_all = current_action + delta_action_all
            temp_action=temp_action.detach()
            for idx in attacked_agent_id:
                temp_action[0][idx] = temp_action_all[0][idx]
            temp_action=temp_action.detach().requires_grad_(True)

        current_action=temp_action.detach().requires_grad_(True)
        #print("current_action2",current_action)

    elif args.attack_target_method=="state_and_action":
        #print("obs0",obs0)
        #print("action0",action0)
        for i in range(max(niters_o,niters_a)):
            temp_action=current_action.clone().detach().requires_grad_(True)
            critic_out_adv, critic_hidden_states_ = learner.critic(current_obs,temp_action,critic_hidden_states)
            if args.learner=="maddpg_learner":
                mix_value_adv=critic_out_adv
            else:
                mix_value_adv = learner.mixer(critic_out_adv.view(batch.batch_size, -1, 1), current_obs_batch)
            distance_action = torch.norm(action0 - temp_action, p=2)
            distance_state= torch.norm(obs0 - current_obs, p=2)
            #print("distance_action",distance_action)
            #print("distance_state",distance_state)
            loss = (-mix_value_adv.sum()*0.001+0.500*distance_action+0.499*distance_state)
            loss.backward()
            learner.critic_optimiser.zero_grad()

            #计算扰动状态、动作
            grad_adv_obs = current_obs.grad
            grad_adv_action = temp_action.grad

            with torch.no_grad():
                adv_obs_update_all = current_obs + step_size_obs * grad_adv_obs.sign()
                delta_obs_all = torch.clamp(adv_obs_update_all - obs0, -epsilon_obs, epsilon_obs)
                current_obs_all = obs0 + delta_obs_all
            current_obs=current_obs.detach()
            for idx in attacked_agent_id:
                current_obs[idx] = current_obs_all[idx]

            #计算state对应的action
            adv_transition_data = {
                "state": transition_data["state"],
                "avail_actions": transition_data["avail_actions"],
                "obs": current_obs
                # "obs": [adv_inputs[:,0:obs_shape]]
            }
            adv_batch.update(adv_transition_data, ts=t)
            if getattr(args, "action_selector", "epsilon_greedy") == "gumbel":
                current_action, hidden_states_ = model.select_actions(adv_batch, t_ep=t, t_env=t_env, test_mode=test_mode, explore=(not test_mode), hidden_states=hidden_states)
            else:
                current_action, hidden_states_ = model.select_actions(adv_batch, t_ep=t, t_env=t_env, test_mode=test_mode, hidden_states=hidden_states)
            
            current_obs=current_obs.detach().requires_grad_(True)
            #current_obs_batch = current_obs.reshape(1, 1, -1).detach()
            current_action=current_action.detach().requires_grad_(True)

            with torch.no_grad():
                adv_actions_update_all = temp_action + step_size_action * grad_adv_action.sign()
                delta_action_all = torch.clamp(adv_actions_update_all - current_action, -epsilon_action, epsilon_action)
                temp_action_all = current_action + delta_action_all
            temp_action=current_action.clone().detach()
            for idx in attacked_agent_id:
                temp_action[0][idx] = temp_action_all[0][idx]

        current_action=temp_action.detach().requires_grad_(True)
        #print("current_action2",current_action)

    elif args.attack_target_method=="state_then_action_loss_q":
        #print("obs0",obs0)
        #print("actions",actions)
        for i in range(niters_o):
            critic_out_adv, critic_hidden_states_ = learner.critic(current_obs,current_action,critic_hidden_states)
            #print(critic_out_adv, critic_hidden_states_)
            if args.learner=="maddpg_learner":
                mix_value_adv=critic_out_adv
            else:
                mix_value_adv = learner.mixer(critic_out_adv.view(batch.batch_size, -1, 1), current_obs_batch)
            distance = torch.norm(action0 - current_action, p=2)
            loss = (-mix_value_adv.sum()*(1-1e-6)+distance*1e-6)
            #loss = -mix_value_adv.sum()
            #print("loss_i",i,loss)
            loss.backward()
            learner.critic_optimiser.zero_grad()
            #计算扰动状态
            grad_adv_obs = current_obs.grad
            #print("grad_adv_obs",grad_adv_obs)
            with torch.no_grad():
                adv_obs_update_all = current_obs + step_size_obs * grad_adv_obs.sign()
                delta_obs_all = torch.clamp(adv_obs_update_all - obs0, -epsilon_obs, epsilon_obs)
                current_obs_all = obs0 + delta_obs_all
            current_obs=current_obs.detach()
            #print("current_obs",current_obs)
            #print("current_obs_all",current_obs_all)
            for idx in attacked_agent_id:
                current_obs[idx] = current_obs_all[idx]
            #计算state对应的action
            adv_transition_data = {
                "state": transition_data["state"],
                "avail_actions": transition_data["avail_actions"],
                "obs": current_obs
                # "obs": [adv_inputs[:,0:obs_shape]]
            }
            adv_batch.update(adv_transition_data, ts=t)
            if getattr(args, "action_selector", "epsilon_greedy") == "gumbel":
                current_action, hidden_states_ = model.select_actions(adv_batch, t_ep=t, t_env=t_env, test_mode=test_mode, explore=(not test_mode), hidden_states=hidden_states)
            else:
                current_action, hidden_states_ = model.select_actions(adv_batch, t_ep=t, t_env=t_env, test_mode=test_mode, hidden_states=hidden_states)
            current_obs=current_obs.detach().requires_grad_(True)
            #current_obs_batch = current_obs.reshape(1, 1, -1).detach()
            current_action=current_action.detach().requires_grad_(True)

        #print("current_obs1",current_obs)
        #print("current_action1",current_action)

        temp_action=current_action.clone().detach().requires_grad_(True)
        #current_obs_batch = current_obs.reshape(1, 1, -1).detach()
        for j in range(niters_a):
            critic_out_adv, critic_hidden_states_ = learner.critic(current_obs,temp_action,critic_hidden_states)
            if args.learner=="maddpg_learner":
                mix_value_adv=critic_out_adv
            else:
                mix_value_adv = learner.mixer(critic_out_adv.view(batch.batch_size, -1, 1), current_obs_batch)
            #mix_value_adv = learner.mixer(critic_out_adv.view(self.batch.batch_size, -1, 1), self.batch["state"][:, self.t:self.t + 1])
            #self.batch["state"]这里好像有问题
            distance = torch.norm(action0 - temp_action, p=2)
            #loss = (-mix_value_adv.sum()*0.01+distance*0.99)
            #print("action0",action0)
            #print("temp_action1",temp_action)
            #print("current_action2",current_action)
            loss = -mix_value_adv.sum()
            #print("loss_j",j,loss)
            loss.backward()
            learner.critic_optimiser.zero_grad()
            #计算扰动动作
            grad_adv_action = temp_action.grad
            #print("grad_adv_actions",grad_adv_action)
            with torch.no_grad():
                adv_actions_update_all = temp_action + step_size_action * grad_adv_action.sign()
                delta_action_all = torch.clamp(adv_actions_update_all - current_action, -epsilon_action, epsilon_action)
                temp_action_all = current_action + delta_action_all
            temp_action=temp_action.detach()
            for idx in attacked_agent_id:
                temp_action[0][idx] = temp_action_all[0][idx]
            temp_action=temp_action.detach().requires_grad_(True)

        current_action=temp_action.detach().requires_grad_(True)
        #print("current_action2",current_action)

    elif args.attack_target_method=="state_then_action_loss_a":
        #print("obs0",obs0)
        #print("actions",actions)
        for i in range(niters_o):
            critic_out_adv, critic_hidden_states_ = learner.critic(current_obs,current_action,critic_hidden_states)
            #print(critic_out_adv, critic_hidden_states_)
            if args.learner=="maddpg_learner":
                mix_value_adv=critic_out_adv
            else:
                mix_value_adv = learner.mixer(critic_out_adv.view(batch.batch_size, -1, 1), current_obs_batch)
            distance = torch.norm(action0 - current_action, p=2)
            loss = (-mix_value_adv.sum()*1e-6+distance*(1 - 1e-6))
            #print("loss_i",i,loss)
            loss.backward()
            learner.critic_optimiser.zero_grad()
            #计算扰动状态
            grad_adv_obs = current_obs.grad
            #print("grad_adv_obs",grad_adv_obs)
            with torch.no_grad():
                adv_obs_update_all = current_obs + step_size_obs * grad_adv_obs.sign()
                delta_obs_all = torch.clamp(adv_obs_update_all - obs0, -epsilon_obs, epsilon_obs)
                current_obs_all = obs0 + delta_obs_all
            current_obs=current_obs.detach()
            #print("current_obs",current_obs)
            #print("current_obs_all",current_obs_all)
            for idx in attacked_agent_id:
                current_obs[idx] = current_obs_all[idx]
            #计算state对应的action
            adv_transition_data = {
                "state": transition_data["state"],
                "avail_actions": transition_data["avail_actions"],
                "obs": current_obs
                # "obs": [adv_inputs[:,0:obs_shape]]
            }
            adv_batch.update(adv_transition_data, ts=t)
            if getattr(args, "action_selector", "epsilon_greedy") == "gumbel":
                current_action, hidden_states_ = model.select_actions(adv_batch, t_ep=t, t_env=t_env, test_mode=test_mode, explore=(not test_mode), hidden_states=hidden_states)
            else:
                current_action, hidden_states_ = model.select_actions(adv_batch, t_ep=t, t_env=t_env, test_mode=test_mode, hidden_states=hidden_states)
            current_obs=current_obs.detach().requires_grad_(True)
            #current_obs_batch = current_obs.reshape(1, 1, -1).detach()
            current_action=current_action.detach().requires_grad_(True)

        #print("current_obs1",current_obs)
        #print("current_action1",current_action)

        temp_action=current_action.clone().detach().requires_grad_(True)
        #current_obs_batch = current_obs.reshape(1, 1, -1).detach()
        for j in range(niters_a):
            critic_out_adv, critic_hidden_states_ = learner.critic(current_obs,temp_action,critic_hidden_states)
            if args.learner=="maddpg_learner":
                mix_value_adv=critic_out_adv
            else:
                mix_value_adv = learner.mixer(critic_out_adv.view(batch.batch_size, -1, 1), current_obs_batch)
            #mix_value_adv = learner.mixer(critic_out_adv.view(self.batch.batch_size, -1, 1), self.batch["state"][:, self.t:self.t + 1])
            #self.batch["state"]这里好像有问题
            distance = torch.norm(action0 - temp_action, p=2)
            #loss = (-mix_value_adv.sum()*0.01+distance*0.99)
            #print("action0",action0)
            #print("temp_action1",temp_action)
            #print("current_action2",current_action)
            loss = -mix_value_adv.sum()
            #print("loss_j",j,loss)
            loss.backward()
            learner.critic_optimiser.zero_grad()
            #计算扰动动作
            grad_adv_action = temp_action.grad
            #print("grad_adv_actions",grad_adv_action)
            with torch.no_grad():
                adv_actions_update_all = temp_action + step_size_action * grad_adv_action.sign()
                delta_action_all = torch.clamp(adv_actions_update_all - current_action, -epsilon_action, epsilon_action)
                temp_action_all = current_action + delta_action_all
            temp_action=temp_action.detach()
            for idx in attacked_agent_id:
                temp_action[0][idx] = temp_action_all[0][idx]
            temp_action=temp_action.detach().requires_grad_(True)

        current_action=temp_action.detach().requires_grad_(True)
        #print("current_action2",current_action)

    elif args.attack_target_method=="random_s_action":
        #随机生成最大扰动状态
        current_obs=current_obs.detach()
        #print("current_obs1",current_obs)
        random_obs = torch.rand_like(current_obs) - 0.5
        adv_obs_update_all = current_obs.clone() + epsilon_obs * random_obs.sign()
        delta_obs_all = torch.clamp(adv_obs_update_all - current_obs, -epsilon_obs, epsilon_obs)
        current_obs_all = current_obs.clone() + delta_obs_all
        for idx in attacked_agent_id:
            current_obs[idx] = current_obs_all[idx]
        #print("current_obs2",current_obs)
        
        adv_transition_data = {
            "state": transition_data["state"],
            "avail_actions": transition_data["avail_actions"],
            "obs": current_obs
        }
        adv_batch.update(adv_transition_data, ts=t)
        if getattr(args, "action_selector", "epsilon_greedy") == "gumbel":
            current_action, hidden_states_ = model.select_actions(adv_batch, t_ep=t, t_env=t_env, test_mode=test_mode, explore=(not test_mode), hidden_states=hidden_states)
        else:
            current_action, hidden_states_ = model.select_actions(adv_batch, t_ep=t, t_env=t_env, test_mode=test_mode, hidden_states=hidden_states)
        current_action=current_action.detach()

        temp_action=current_action.clone().detach().requires_grad_(True)
        #current_obs_batch = current_obs.reshape(1, 1, -1).detach()
        for j in range(niters_a):
            critic_out_adv, critic_hidden_states_ = learner.critic(current_obs,temp_action,critic_hidden_states)
            if args.learner=="maddpg_learner":
                mix_value_adv=critic_out_adv
            else:
                mix_value_adv = learner.mixer(critic_out_adv.view(batch.batch_size, -1, 1), current_obs_batch)
            #mix_value_adv = learner.mixer(critic_out_adv.view(self.batch.batch_size, -1, 1), self.batch["state"][:, self.t:self.t + 1])
            #self.batch["state"]这里好像有问题
            distance = torch.norm(current_action - temp_action, p=2)
            loss = (-mix_value_adv.sum()*0.01+distance*0.99)
            #print("current_action1",j,current_action)
            #print("temp_action2",temp_action)
            #loss = -mix_value_adv.sum()
            #print("loss_j",j,loss)
            loss.backward()
            learner.critic_optimiser.zero_grad()
            #计算扰动动作
            grad_adv_action = temp_action.grad
            #print("grad_adv_actions",grad_adv_action)
            with torch.no_grad():
                adv_actions_update_all = temp_action + step_size_action * grad_adv_action.sign()
                delta_action_all = torch.clamp(adv_actions_update_all - current_action, -epsilon_action, epsilon_action)
                temp_action_all = current_action + delta_action_all
            temp_action=temp_action.detach()
            for idx in attacked_agent_id:
                temp_action[0][idx] = temp_action_all[0][idx]
            temp_action=temp_action.detach().requires_grad_(True)
        current_action=temp_action.detach().requires_grad_(True)

    return current_obs,current_action,hidden_states_,critic_hidden_states_

def attack_sa_mujoco(args,model,obs0,actions,learner, transition_data, batch, adv_batch, t, t_env,test_mode,n_agents,critic_hidden_states,hidden_states,attacked_agent_id):
    # print("self.env.get_obs()",self.env.get_obs())
    # print("actions1",actions)
    epsilon_obs = getattr(args, "epsilon_ball", 0.02) # 状态扰动预算
    epsilon_action = getattr(args, "epsilon_action", 0.2) # 动作扰动预算
    niters_o = getattr(args, "attack_niters", 20) # 状态攻击迭代次数
    niters_a = getattr(args, "attack_niters_a", 20) # 动作攻击迭代次数
    step_size_obs = epsilon_obs / niters_o # 状态扰动步长
    step_size_action = epsilon_action / niters_a # 动作扰动步长
    #print("learner:",learner._build_inputs(self.batch, self.t))
    #print("model:",self.mac._build_inputs(self.batch, self.t))

    action0=actions.clone().detach().requires_grad_(True)
    state0=learner._build_inputs(batch, t).requires_grad_(True)
    current_obs=obs0.clone().detach().requires_grad_(True)
    current_action=action0.clone().detach().requires_grad_(True)
    #current_obs_batch = current_obs.reshape(1, 1, -1).detach()   #shape: (1, 1, 48)、self.batch["state"][:, self.t:self.t +
    current_obs_batch = obs0.clone().reshape(1, 1, -1).detach()

    print("obs0",obs0)
    print("state0",state0)

    if args.attack_target_method=="action_in_state":
        for i in range(niters_o):
            #攻击state
            critic_out_adv, critic_hidden_states_ = learner.critic(current_obs,current_action,critic_hidden_states)
            #print("current_obs_batch",current_obs_batch)
            #print("self.batch",self.batch["state"][:, self.t:self.t + 1])
            mix_value_adv = learner.mixer(critic_out_adv.view(batch.batch_size, -1, 1), current_obs_batch)
            #mix_value_adv = learner.mixer(critic_out_adv.view(self.batch.batch_size, -1, 1), self.batch["state"][:, self.t:self.t + 1])
            #self.batch["state"]这里好像有问题
            loss = -mix_value_adv.sum()
            #print("loss_i",i,loss)
            loss.backward()
            learner.critic_optimiser.zero_grad()
            #print("current_obs1",current_obs)
            #print("state",self.batch["state"][:, self.t:self.t + 
            #计算扰动状态
            grad_adv_obs = current_obs.grad
            #print("grad_adv_obs",grad_adv_obs)
            with torch.no_grad():
                adv_obs_update_all = current_obs + step_size_obs * grad_adv_obs.sign()
                delta_obs_all = torch.clamp(adv_obs_update_all - obs0, -epsilon_obs, epsilon_obs)
                current_obs_all = obs0 + delta_obs_all
            current_obs=current_obs.detach()
            for idx in attacked_agent_id:
                current_obs[idx] = current_obs_all[idx]
            
            #print("current_obs1",current_o
            #计算state对应的action
            adv_transition_data = {
                "state": transition_data["state"],
                "avail_actions": transition_data["avail_actions"],
                "obs": current_obs
            }
            adv_batch.update(adv_transition_data, ts=t)
            if getattr(args, "action_selector", "epsilon_greedy") == "gumbel":
                current_action, hidden_states_ = model.select_actions(adv_batch, t_ep=t, t_env=t_env, test_mode=test_mode, explore=(not test_mode), hidden_states=hidden_states)
            else:
                current_action, hidden_states_ = model.select_actions(adv_batch, t_ep=t, t_env=t_env, test_mode=test_mode, hidden_states=hidden_states)
            current_obs=current_obs.detach().requires_grad_(True)
            temp_action=current_action.clone().detach().requires_grad_(True)
            #current_obs_batch = current_obs.reshape(1, 1, -1).detach()
            #print("current_obs",current_obs)
            #print("current_action1",current_acti
            #攻击action
            for j in range(niters_a):
                critic_out_adv, critic_hidden_states_ = learner.critic(current_obs,temp_action,critic_hidden_states)
                mix_value_adv = learner.mixer(critic_out_adv.view(batch.batch_size, -1, 1), current_obs_batch)
                #mix_value_adv = learner.mixer(critic_out_adv.view(self.batch.batch_size, -1, 1), self.batch["state"][:, self.t:self.t + 1])
                #self.batch["state"]这里好像有问题
                loss = -mix_value_adv.sum()
                #print("loss_j",j,loss)
                loss.backward()
                learner.critic_optimiser.zero_grad()
                #计算扰动动作
                grad_adv_action = temp_action.grad
                #print("grad_adv_actions",grad_adv_action)
                with torch.no_grad():
                    adv_actions_update_all = temp_action + step_size_action * grad_adv_action.sign()
                    delta_action_all = torch.clamp(adv_actions_update_all - current_action, -epsilon_action, epsilon_action)
                    temp_action_all = current_action + delta_action_all
                temp_action=temp_action.detach()
                for idx in attacked_agent_id:
                    temp_action[0][idx] = temp_action_all[0][idx]
                temp_action=temp_action.detach().requires_grad_(True)
            current_action=temp_action.detach().requires_grad_(True)

    elif args.attack_target_method=="test":
        adv_transition_data = {
            "state": transition_data["state"],
            "avail_actions": transition_data["avail_actions"],
            "obs": current_obs
        }
        adv_batch.update(adv_transition_data, ts=t)
        if getattr(args, "action_selector", "epsilon_greedy") == "gumbel":
            current_action, hidden_states_ = model.select_actions(adv_batch, t_ep=t, t_env=t_env, test_mode=test_mode, explore=(not test_mode), hidden_states=hidden_states)
        else:
            current_action, hidden_states_ = model.select_actions(adv_batch, t_ep=t, t_env=t_env, test_mode=test_mode, hidden_states=hidden_states)
        current_action=current_action.detach().requires_grad_(True)
        current_obs_batch = current_obs.reshape(1, 1, -1).detach()
        critic_out_adv, critic_hidden_states_ = learner.critic(current_obs,current_action,critic_hidden_states)
        mix_value_adv = learner.mixer(critic_out_adv.view(batch.batch_size, -1, 1), current_obs_batch)
        value_min = mix_value_adv.sum()
        for j in range(args.sample_number):
            sampled_actions = sample_n_ball_pytorch(center_point=current_action,radius=epsilon_action)
            temp_action=current_action.clone().detach()
            for idx in attacked_agent_id:
               temp_action[0][idx] = sampled_actions[0][idx]
            temp_action=temp_action.detach().requires_grad_(True)
            critic_out_adv, critic_hidden_states_ = learner.critic(current_obs,temp_action,critic_hidden_states)
            mix_value_adv = learner.mixer(critic_out_adv.view(batch.batch_size, -1, 1), current_obs_batch)
            value_temp = mix_value_adv.sum()
            learner.critic_optimiser.zero_grad()
            if value_temp<value_min:
                final_action=temp_action.clone().detach().requires_grad_(True)
        
        current_action=final_action.clone().detach().requires_grad_(True)

    elif args.attack_target_method=="random_sa":
        #随机生成最大扰动状态
        current_obs=current_obs.detach()
        random_obs = torch.rand_like(current_obs) - 0.5
        adv_obs_update_all = current_obs.clone() + epsilon_obs * random_obs.sign()
        delta_obs_all = torch.clamp(adv_obs_update_all - current_obs, -epsilon_obs, epsilon_obs)
        current_obs_all = current_obs.clone() + delta_obs_all
        for idx in attacked_agent_id:
            current_obs[idx] = current_obs_all[idx]
        #print("current_obs2",current_obs)
        
        adv_transition_data = {
            "state": transition_data["state"],
            "avail_actions": transition_data["avail_actions"],
            "obs": current_obs
        }
        adv_batch.update(adv_transition_data, ts=t)
        if getattr(args, "action_selector", "epsilon_greedy") == "gumbel":
            current_action, hidden_states_ = model.select_actions(adv_batch, t_ep=t, t_env=t_env, test_mode=test_mode, explore=(not test_mode), hidden_states=hidden_states)
        else:
            current_action, hidden_states_ = model.select_actions(adv_batch, t_ep=t, t_env=t_env, test_mode=test_mode, hidden_states=hidden_states)
        
        #随机生成最大扰动动作
        current_action=current_action.detach()
        #print("action0",action0)
        #print("current_action1",current_action)
        random_action = torch.rand_like(current_action) - 0.5
        #random_action = current_action-action0
        adv_actions_update_all = current_action.clone() + epsilon_action * random_action.sign()
        delta_action_all = torch.clamp(adv_actions_update_all - current_action, -epsilon_action, epsilon_action)
        current_action_all = current_action.clone() + delta_action_all
        for idx in attacked_agent_id:
            current_action[0][idx] = current_action_all[0][idx]
        #print("current_action2",current_action)

        critic_hidden_states_=critic_hidden_states

    elif args.attack_target_method=="random_s":
        #随机生成最大扰动状态
        current_obs=current_obs.detach()
        #print("current_obs1",current_obs)
        random_obs = torch.rand_like(current_obs) - 0.5
        adv_obs_update_all = current_obs.clone() + epsilon_obs * random_obs.sign()
        delta_obs_all = torch.clamp(adv_obs_update_all - current_obs, -epsilon_obs, epsilon_obs)
        current_obs_all = current_obs.clone() + delta_obs_all
        for idx in attacked_agent_id:
            current_obs[idx] = current_obs_all[idx]
        #print("current_obs2",current_obs)
        
        adv_transition_data = {
            "state": transition_data["state"],
            "avail_actions": transition_data["avail_actions"],
            "obs": current_obs
        }
        adv_batch.update(adv_transition_data, ts=t)
        if getattr(args, "action_selector", "epsilon_greedy") == "gumbel":
            current_action, hidden_states_ = model.select_actions(adv_batch, t_ep=t, t_env=t_env, test_mode=test_mode, explore=(not test_mode), hidden_states=hidden_states)
        else:
            current_action, hidden_states_ = model.select_actions(adv_batch, t_ep=t, t_env=t_env, test_mode=test_mode, hidden_states=hidden_states)
        current_action=current_action.detach()
        critic_hidden_states_=critic_hidden_states

    elif args.attack_target_method=="random_a":
        current_obs=current_obs.detach()
        adv_transition_data = {
            "state": transition_data["state"],
            "avail_actions": transition_data["avail_actions"],
            "obs": current_obs
        }
        adv_batch.update(adv_transition_data, ts=t)
        if getattr(args, "action_selector", "epsilon_greedy") == "gumbel":
            current_action, hidden_states_ = model.select_actions(adv_batch, t_ep=t, t_env=t_env, test_mode=test_mode, explore=(not test_mode), hidden_states=hidden_states)
        else:
            current_action, hidden_states_ = model.select_actions(adv_batch, t_ep=t, t_env=t_env, test_mode=test_mode, hidden_states=hidden_states)
        
        #随机生成最大扰动动作
        current_action=current_action.detach()
        #print("action0",action0)
        #print("current_action1",current_action)
        random_action = torch.rand_like(current_action) - 0.5
        #random_action = current_action-action0
        adv_actions_update_all = current_action.clone() + epsilon_action * random_action.sign()
        delta_action_all = torch.clamp(adv_actions_update_all - current_action, -epsilon_action, epsilon_action)
        current_action_all = current_action.clone() + delta_action_all
        for idx in attacked_agent_id:
            current_action[0][idx] = current_action_all[0][idx]
        #print("current_action2",current_action)

        critic_hidden_states_=critic_hidden_states

    elif args.attack_target_method=="ablation_state":
        for i in range(niters_o):
            critic_out_adv, critic_hidden_states_ = learner.critic(current_obs,current_action,critic_hidden_states)
            if args.learner=="maddpg_learner":
                mix_value_adv=critic_out_adv
            else:
                mix_value_adv = learner.mixer(critic_out_adv.view(batch.batch_size, -1, 1), current_obs_batch)
            distance = torch.norm(action0 - current_action, p=2)
            loss = (-mix_value_adv.sum()*0.01+distance*0.99)
            #loss = -mix_value_adv.sum()
            #print("loss_i",i,mix_value_adv.sum().item()/100,distance.item(),loss)
            loss.backward()
            learner.critic_optimiser.zero_grad()
            #计算扰动状态
            grad_adv_obs = current_obs.grad
            #print("grad_adv_obs",grad_adv_obs)
            with torch.no_grad():
                adv_obs_update_all = current_obs + step_size_obs * grad_adv_obs.sign()
                delta_obs_all = torch.clamp(adv_obs_update_all - obs0, -epsilon_obs, epsilon_obs)
                current_obs_all = obs0 + delta_obs_all
            current_obs=current_obs.detach()
            for idx in attacked_agent_id:
                current_obs[idx] = current_obs_all[idx]
            #计算state对应的action
            adv_transition_data = {
                "state": transition_data["state"],
                "avail_actions": transition_data["avail_actions"],
                "obs": current_obs
                # "obs": [adv_inputs[:,0:obs_shape]]
            }
            adv_batch.update(adv_transition_data, ts=t)
            if getattr(args, "action_selector", "epsilon_greedy") == "gumbel":
                current_action, hidden_states_ = model.select_actions(adv_batch, t_ep=t, t_env=t_env, test_mode=test_mode, explore=(not test_mode), hidden_states=hidden_states)
            else:
                current_action, hidden_states_ = model.select_actions(adv_batch, t_ep=t, t_env=t_env, test_mode=test_mode, hidden_states=hidden_states)
            current_obs=current_obs.detach().requires_grad_(True)
            #current_obs_batch = current_obs.reshape(1, 1, -1).detach()
            current_action=current_action.detach().requires_grad_(True)

    elif args.attack_target_method=="only_state":
        for i in range(niters_o):
            critic_out_adv, critic_hidden_states_ = learner.critic(state0,current_action,critic_hidden_states)
            if args.learner=="maddpg_learner":
                mix_value_adv=critic_out_adv
            else:
                mix_value_adv = learner.mixer(critic_out_adv.view(batch.batch_size, -1, 1), current_obs_batch)
            distance = torch.norm(action0 - current_action, p=2)
            loss = -mix_value_adv.sum()
            loss.backward()
            learner.critic_optimiser.zero_grad()

            #计算扰动状态 
            grad_adv_obs = current_obs.grad
            with torch.no_grad():
                adv_obs_update_all = current_obs + step_size_obs * grad_adv_obs.sign()
                delta_obs_all = torch.clamp(adv_obs_update_all - obs0, -epsilon_obs, epsilon_obs)
                current_obs_all = obs0 + delta_obs_all
            current_obs=current_obs.detach()
            for idx in attacked_agent_id:
                current_obs[idx] = current_obs_all[idx]
            current_obs=current_obs.detach().requires_grad_(True)    
        #计算state对应的action
        adv_transition_data = {
            "state": transition_data["state"],
            "avail_actions": transition_data["avail_actions"],
            "obs": current_obs
        }
        adv_batch.update(adv_transition_data, ts=t)
        if getattr(args, "action_selector", "epsilon_greedy") == "gumbel":
            current_action, hidden_states_ = model.select_actions(adv_batch, t_ep=t, t_env=t_env, test_mode=test_mode, explore=(not test_mode), hidden_states=hidden_states)
        else:
            current_action, hidden_states_ = model.select_actions(adv_batch, t_ep=t, t_env=t_env, test_mode=test_mode, hidden_states=hidden_states)
        current_obs=current_obs.detach().requires_grad_(True)
        current_action=current_action.detach().requires_grad_(True)
    
    elif args.attack_target_method=="ablation_action":
        #计算state对应的action
        adv_transition_data = {
            "state": transition_data["state"],
            "avail_actions": transition_data["avail_actions"],
            "obs": current_obs
        }
        adv_batch.update(adv_transition_data, ts=t)
        if getattr(args, "action_selector", "epsilon_greedy") == "gumbel":
            current_action, hidden_states_ = model.select_actions(adv_batch, t_ep=t, t_env=t_env, test_mode=test_mode, explore=(not test_mode), hidden_states=hidden_states)
        else:
            current_action, hidden_states_ = model.select_actions(adv_batch, t_ep=t, t_env=t_env, test_mode=test_mode, hidden_states=hidden_states)
        
        temp_action=current_action.clone().detach().requires_grad_(True)
        #current_obs_batch = current_obs.reshape(1, 1, -1).detach()
        for j in range(niters_a):
            critic_out_adv, critic_hidden_states_ = learner.critic(current_obs,temp_action,critic_hidden_states)
            if args.learner=="maddpg_learner":
                mix_value_adv=critic_out_adv
            else:
                mix_value_adv = learner.mixer(critic_out_adv.view(batch.batch_size, -1, 1), current_obs_batch)
            #mix_value_adv = learner.mixer(critic_out_adv.view(self.batch.batch_size, -1, 1), self.batch["state"][:, self.t:self.t + 1])
            #self.batch["state"]这里好像有问题
            distance = torch.norm(current_action - temp_action, p=2)
            loss = (-mix_value_adv.sum()*0.01+distance*0.99)
            #print("current_action1",j,current_action)
            #print("temp_action2",temp_action)
            #loss = -mix_value_adv.sum()
            #print("loss_j",j,loss)
            loss.backward()
            learner.critic_optimiser.zero_grad()
            #计算扰动动作
            grad_adv_action = temp_action.grad
            #print("grad_adv_actions",grad_adv_action)
            with torch.no_grad():
                adv_actions_update_all = temp_action + step_size_action * grad_adv_action.sign()
                delta_action_all = torch.clamp(adv_actions_update_all - current_action, -epsilon_action, epsilon_action)
                temp_action_all = current_action + delta_action_all
            temp_action=temp_action.detach()
            for idx in attacked_agent_id:
                temp_action[0][idx] = temp_action_all[0][idx]
            temp_action=temp_action.detach().requires_grad_(True)
        current_action=temp_action.detach().requires_grad_(True)

    elif args.attack_target_method=="only_action":
        #计算state对应的action
        adv_transition_data = {
            "state": transition_data["state"],
            "avail_actions": transition_data["avail_actions"],
            "obs": current_obs
        }
        adv_batch.update(adv_transition_data, ts=t)
        if getattr(args, "action_selector", "epsilon_greedy") == "gumbel":
            current_action, hidden_states_ = model.select_actions(adv_batch, t_ep=t, t_env=t_env, test_mode=test_mode, explore=(not test_mode), hidden_states=hidden_states)
        else:
            current_action, hidden_states_ = model.select_actions(adv_batch, t_ep=t, t_env=t_env, test_mode=test_mode, hidden_states=hidden_states)
        
        temp_action=current_action.clone().detach().requires_grad_(True)
        #current_obs_batch = current_obs.reshape(1, 1, -1).detach()
        for j in range(niters_a):
            critic_out_adv, critic_hidden_states_ = learner.critic(state0,temp_action,critic_hidden_states)
            if args.learner=="maddpg_learner":
                mix_value_adv=critic_out_adv
            else:
                mix_value_adv = learner.mixer(critic_out_adv.view(batch.batch_size, -1, 1), current_obs_batch)
            #mix_value_adv = learner.mixer(critic_out_adv.view(self.batch.batch_size, -1, 1), self.batch["state"][:, self.t:self.t + 1])
            #self.batch["state"]这里好像有问题
            # distance = torch.norm(current_action - temp_action, p=2)
            # loss = (-mix_value_adv.sum()*0.01+distance*0.99)
            #print("current_action1",j,current_action)
            #print("temp_action2",temp_action)
            loss = -mix_value_adv.sum()
            #print("loss_j",j,loss)
            loss.backward()
            learner.critic_optimiser.zero_grad()
            #计算扰动动作
            grad_adv_action = temp_action.grad
            #print("grad_adv_actions",grad_adv_action)
            with torch.no_grad():
                adv_actions_update_all = temp_action + step_size_action * grad_adv_action.sign()
                delta_action_all = torch.clamp(adv_actions_update_all - current_action, -epsilon_action, epsilon_action)
                temp_action_all = current_action + delta_action_all
            temp_action=temp_action.detach()
            for idx in attacked_agent_id:
                temp_action[0][idx] = temp_action_all[0][idx]
            temp_action=temp_action.detach().requires_grad_(True)
        current_action=temp_action.detach().requires_grad_(True)

    elif args.attack_target_method=="state_then_action":
        #print("obs0",obs0)
        #print("actions",actions)
        for i in range(niters_o):
            critic_out_adv, critic_hidden_states_ = learner.critic(state0,current_action,critic_hidden_states)
            #print(critic_out_adv, critic_hidden_states_)
            if args.learner=="maddpg_learner":
                mix_value_adv=critic_out_adv
            else:
                mix_value_adv = learner.mixer(critic_out_adv.view(batch.batch_size, -1, 1), current_obs_batch)
            distance = torch.norm(action0 - current_action, p=2)
            loss = (-mix_value_adv.sum()*0.01+distance*0.99)
            #loss = -mix_value_adv.sum()
            #print("loss_i",i,loss)
            loss.backward()
            learner.critic_optimiser.zero_grad()
            #计算扰动状态
            grad_adv_obs = current_obs.grad
            print("state0_gard",state0.gard)
            #print("grad_adv_obs",grad_adv_obs)
            with torch.no_grad():
                adv_obs_update_all = current_obs + step_size_obs * grad_adv_obs.sign()
                delta_obs_all = torch.clamp(adv_obs_update_all - obs0, -epsilon_obs, epsilon_obs)
                current_obs_all = obs0 + delta_obs_all
            current_obs=current_obs.detach()
            #print("current_obs",current_obs)
            #print("current_obs_all",current_obs_all)
            for idx in attacked_agent_id:
                current_obs[idx] = current_obs_all[idx]
            #计算state对应的action
            adv_transition_data = {
                "state": transition_data["state"],
                "avail_actions": transition_data["avail_actions"],
                "obs": current_obs
                # "obs": [adv_inputs[:,0:obs_shape]]
            }
            adv_batch.update(adv_transition_data, ts=t)
            if getattr(args, "action_selector", "epsilon_greedy") == "gumbel":
                current_action, hidden_states_ = model.select_actions(adv_batch, t_ep=t, t_env=t_env, test_mode=test_mode, explore=(not test_mode), hidden_states=hidden_states)
            else:
                current_action, hidden_states_ = model.select_actions(adv_batch, t_ep=t, t_env=t_env, test_mode=test_mode, hidden_states=hidden_states)
            current_obs=current_obs.detach().requires_grad_(True)
            #current_obs_batch = current_obs.reshape(1, 1, -1).detach()
            current_action=current_action.detach().requires_grad_(True)

        #print("current_obs1",current_obs)
        #print("current_action1",current_action)

        temp_action=current_action.clone().detach().requires_grad_(True)
        #current_obs_batch = current_obs.reshape(1, 1, -1).detach()
        for j in range(niters_a):
            critic_out_adv, critic_hidden_states_ = learner.critic(current_obs,temp_action,critic_hidden_states)
            if args.learner=="maddpg_learner":
                mix_value_adv=critic_out_adv
            else:
                mix_value_adv = learner.mixer(critic_out_adv.view(batch.batch_size, -1, 1), current_obs_batch)
            #mix_value_adv = learner.mixer(critic_out_adv.view(self.batch.batch_size, -1, 1), self.batch["state"][:, self.t:self.t + 1])
            #self.batch["state"]这里好像有问题
            distance = torch.norm(action0 - temp_action, p=2)
            loss = (-mix_value_adv.sum()*0.01+distance*0.99)
            #print("action0",action0)
            #print("temp_action1",temp_action)
            #print("current_action2",current_action)
            #loss = -mix_value_adv.sum()
            #print("loss_j",j,loss)
            loss.backward()
            learner.critic_optimiser.zero_grad()
            #计算扰动动作
            grad_adv_action = temp_action.grad
            #print("grad_adv_actions",grad_adv_action)
            with torch.no_grad():
                adv_actions_update_all = temp_action + step_size_action * grad_adv_action.sign()
                delta_action_all = torch.clamp(adv_actions_update_all - current_action, -epsilon_action, epsilon_action)
                temp_action_all = current_action + delta_action_all
            temp_action=temp_action.detach()
            for idx in attacked_agent_id:
                temp_action[0][idx] = temp_action_all[0][idx]
            temp_action=temp_action.detach().requires_grad_(True)

        current_action=temp_action.detach().requires_grad_(True)
        #print("current_action2",current_action)

    elif args.attack_target_method=="state_and_action":
        #print("obs0",obs0)
        #print("action0",action0)
        for i in range(max(niters_o,niters_a)):
            temp_action=current_action.clone().detach().requires_grad_(True)
            critic_out_adv, critic_hidden_states_ = learner.critic(current_obs,temp_action,critic_hidden_states)
            if args.learner=="maddpg_learner":
                mix_value_adv=critic_out_adv
            else:
                mix_value_adv = learner.mixer(critic_out_adv.view(batch.batch_size, -1, 1), current_obs_batch)
            distance_action = torch.norm(action0 - temp_action, p=2)
            distance_state= torch.norm(obs0 - current_obs, p=2)
            #print("distance_action",distance_action)
            #print("distance_state",distance_state)
            loss = (-mix_value_adv.sum()*0.001+0.500*distance_action+0.499*distance_state)
            loss.backward()
            learner.critic_optimiser.zero_grad()

            #计算扰动状态、动作
            grad_adv_obs = current_obs.grad
            grad_adv_action = temp_action.grad

            with torch.no_grad():
                adv_obs_update_all = current_obs + step_size_obs * grad_adv_obs.sign()
                delta_obs_all = torch.clamp(adv_obs_update_all - obs0, -epsilon_obs, epsilon_obs)
                current_obs_all = obs0 + delta_obs_all
            current_obs=current_obs.detach()
            for idx in attacked_agent_id:
                current_obs[idx] = current_obs_all[idx]

            #计算state对应的action
            adv_transition_data = {
                "state": transition_data["state"],
                "avail_actions": transition_data["avail_actions"],
                "obs": current_obs
                # "obs": [adv_inputs[:,0:obs_shape]]
            }
            adv_batch.update(adv_transition_data, ts=t)
            if getattr(args, "action_selector", "epsilon_greedy") == "gumbel":
                current_action, hidden_states_ = model.select_actions(adv_batch, t_ep=t, t_env=t_env, test_mode=test_mode, explore=(not test_mode), hidden_states=hidden_states)
            else:
                current_action, hidden_states_ = model.select_actions(adv_batch, t_ep=t, t_env=t_env, test_mode=test_mode, hidden_states=hidden_states)
            
            current_obs=current_obs.detach().requires_grad_(True)
            #current_obs_batch = current_obs.reshape(1, 1, -1).detach()
            current_action=current_action.detach().requires_grad_(True)

            with torch.no_grad():
                adv_actions_update_all = temp_action + step_size_action * grad_adv_action.sign()
                delta_action_all = torch.clamp(adv_actions_update_all - current_action, -epsilon_action, epsilon_action)
                temp_action_all = current_action + delta_action_all
            temp_action=current_action.clone().detach()
            for idx in attacked_agent_id:
                temp_action[0][idx] = temp_action_all[0][idx]

        current_action=temp_action.detach().requires_grad_(True)
        #print("current_action2",current_action)

    elif args.attack_target_method=="state_then_action_loss_q":
        #print("obs0",obs0)
        #print("actions",actions)
        for i in range(niters_o):
            critic_out_adv, critic_hidden_states_ = learner.critic(current_obs,current_action,critic_hidden_states)
            #print(critic_out_adv, critic_hidden_states_)
            if args.learner=="maddpg_learner":
                mix_value_adv=critic_out_adv
            else:
                mix_value_adv = learner.mixer(critic_out_adv.view(batch.batch_size, -1, 1), current_obs_batch)
            distance = torch.norm(action0 - current_action, p=2)
            loss = (-mix_value_adv.sum()*(1-1e-6)+distance*1e-6)
            #loss = -mix_value_adv.sum()
            #print("loss_i",i,loss)
            loss.backward()
            learner.critic_optimiser.zero_grad()
            #计算扰动状态
            grad_adv_obs = current_obs.grad
            #print("grad_adv_obs",grad_adv_obs)
            with torch.no_grad():
                adv_obs_update_all = current_obs + step_size_obs * grad_adv_obs.sign()
                delta_obs_all = torch.clamp(adv_obs_update_all - obs0, -epsilon_obs, epsilon_obs)
                current_obs_all = obs0 + delta_obs_all
            current_obs=current_obs.detach()
            #print("current_obs",current_obs)
            #print("current_obs_all",current_obs_all)
            for idx in attacked_agent_id:
                current_obs[idx] = current_obs_all[idx]
            #计算state对应的action
            adv_transition_data = {
                "state": transition_data["state"],
                "avail_actions": transition_data["avail_actions"],
                "obs": current_obs
                # "obs": [adv_inputs[:,0:obs_shape]]
            }
            adv_batch.update(adv_transition_data, ts=t)
            if getattr(args, "action_selector", "epsilon_greedy") == "gumbel":
                current_action, hidden_states_ = model.select_actions(adv_batch, t_ep=t, t_env=t_env, test_mode=test_mode, explore=(not test_mode), hidden_states=hidden_states)
            else:
                current_action, hidden_states_ = model.select_actions(adv_batch, t_ep=t, t_env=t_env, test_mode=test_mode, hidden_states=hidden_states)
            current_obs=current_obs.detach().requires_grad_(True)
            #current_obs_batch = current_obs.reshape(1, 1, -1).detach()
            current_action=current_action.detach().requires_grad_(True)

        #print("current_obs1",current_obs)
        #print("current_action1",current_action)

        temp_action=current_action.clone().detach().requires_grad_(True)
        #current_obs_batch = current_obs.reshape(1, 1, -1).detach()
        for j in range(niters_a):
            critic_out_adv, critic_hidden_states_ = learner.critic(current_obs,temp_action,critic_hidden_states)
            if args.learner=="maddpg_learner":
                mix_value_adv=critic_out_adv
            else:
                mix_value_adv = learner.mixer(critic_out_adv.view(batch.batch_size, -1, 1), current_obs_batch)
            #mix_value_adv = learner.mixer(critic_out_adv.view(self.batch.batch_size, -1, 1), self.batch["state"][:, self.t:self.t + 1])
            #self.batch["state"]这里好像有问题
            distance = torch.norm(action0 - temp_action, p=2)
            #loss = (-mix_value_adv.sum()*0.01+distance*0.99)
            #print("action0",action0)
            #print("temp_action1",temp_action)
            #print("current_action2",current_action)
            loss = -mix_value_adv.sum()
            #print("loss_j",j,loss)
            loss.backward()
            learner.critic_optimiser.zero_grad()
            #计算扰动动作
            grad_adv_action = temp_action.grad
            #print("grad_adv_actions",grad_adv_action)
            with torch.no_grad():
                adv_actions_update_all = temp_action + step_size_action * grad_adv_action.sign()
                delta_action_all = torch.clamp(adv_actions_update_all - current_action, -epsilon_action, epsilon_action)
                temp_action_all = current_action + delta_action_all
            temp_action=temp_action.detach()
            for idx in attacked_agent_id:
                temp_action[0][idx] = temp_action_all[0][idx]
            temp_action=temp_action.detach().requires_grad_(True)

        current_action=temp_action.detach().requires_grad_(True)
        #print("current_action2",current_action)

    elif args.attack_target_method=="state_then_action_loss_a":
        #print("obs0",obs0)
        #print("actions",actions)
        for i in range(niters_o):
            critic_out_adv, critic_hidden_states_ = learner.critic(current_obs,current_action,critic_hidden_states)
            #print(critic_out_adv, critic_hidden_states_)
            if args.learner=="maddpg_learner":
                mix_value_adv=critic_out_adv
            else:
                mix_value_adv = learner.mixer(critic_out_adv.view(batch.batch_size, -1, 1), current_obs_batch)
            distance = torch.norm(action0 - current_action, p=2)
            loss = (-mix_value_adv.sum()*1e-6+distance*(1 - 1e-6))
            #print("loss_i",i,loss)
            loss.backward()
            learner.critic_optimiser.zero_grad()
            #计算扰动状态
            grad_adv_obs = current_obs.grad
            #print("grad_adv_obs",grad_adv_obs)
            with torch.no_grad():
                adv_obs_update_all = current_obs + step_size_obs * grad_adv_obs.sign()
                delta_obs_all = torch.clamp(adv_obs_update_all - obs0, -epsilon_obs, epsilon_obs)
                current_obs_all = obs0 + delta_obs_all
            current_obs=current_obs.detach()
            #print("current_obs",current_obs)
            #print("current_obs_all",current_obs_all)
            for idx in attacked_agent_id:
                current_obs[idx] = current_obs_all[idx]
            #计算state对应的action
            adv_transition_data = {
                "state": transition_data["state"],
                "avail_actions": transition_data["avail_actions"],
                "obs": current_obs
                # "obs": [adv_inputs[:,0:obs_shape]]
            }
            adv_batch.update(adv_transition_data, ts=t)
            if getattr(args, "action_selector", "epsilon_greedy") == "gumbel":
                current_action, hidden_states_ = model.select_actions(adv_batch, t_ep=t, t_env=t_env, test_mode=test_mode, explore=(not test_mode), hidden_states=hidden_states)
            else:
                current_action, hidden_states_ = model.select_actions(adv_batch, t_ep=t, t_env=t_env, test_mode=test_mode, hidden_states=hidden_states)
            current_obs=current_obs.detach().requires_grad_(True)
            #current_obs_batch = current_obs.reshape(1, 1, -1).detach()
            current_action=current_action.detach().requires_grad_(True)

        #print("current_obs1",current_obs)
        #print("current_action1",current_action)

        temp_action=current_action.clone().detach().requires_grad_(True)
        #current_obs_batch = current_obs.reshape(1, 1, -1).detach()
        for j in range(niters_a):
            critic_out_adv, critic_hidden_states_ = learner.critic(current_obs,temp_action,critic_hidden_states)
            if args.learner=="maddpg_learner":
                mix_value_adv=critic_out_adv
            else:
                mix_value_adv = learner.mixer(critic_out_adv.view(batch.batch_size, -1, 1), current_obs_batch)
            #mix_value_adv = learner.mixer(critic_out_adv.view(self.batch.batch_size, -1, 1), self.batch["state"][:, self.t:self.t + 1])
            #self.batch["state"]这里好像有问题
            distance = torch.norm(action0 - temp_action, p=2)
            #loss = (-mix_value_adv.sum()*0.01+distance*0.99)
            #print("action0",action0)
            #print("temp_action1",temp_action)
            #print("current_action2",current_action)
            loss = -mix_value_adv.sum()
            #print("loss_j",j,loss)
            loss.backward()
            learner.critic_optimiser.zero_grad()
            #计算扰动动作
            grad_adv_action = temp_action.grad
            #print("grad_adv_actions",grad_adv_action)
            with torch.no_grad():
                adv_actions_update_all = temp_action + step_size_action * grad_adv_action.sign()
                delta_action_all = torch.clamp(adv_actions_update_all - current_action, -epsilon_action, epsilon_action)
                temp_action_all = current_action + delta_action_all
            temp_action=temp_action.detach()
            for idx in attacked_agent_id:
                temp_action[0][idx] = temp_action_all[0][idx]
            temp_action=temp_action.detach().requires_grad_(True)

        current_action=temp_action.detach().requires_grad_(True)
        #print("current_action2",current_action)

    elif args.attack_target_method=="random_s_action":
        #随机生成最大扰动状态
        current_obs=current_obs.detach()
        #print("current_obs1",current_obs)
        random_obs = torch.rand_like(current_obs) - 0.5
        adv_obs_update_all = current_obs.clone() + epsilon_obs * random_obs.sign()
        delta_obs_all = torch.clamp(adv_obs_update_all - current_obs, -epsilon_obs, epsilon_obs)
        current_obs_all = current_obs.clone() + delta_obs_all
        for idx in attacked_agent_id:
            current_obs[idx] = current_obs_all[idx]
        #print("current_obs2",current_obs)
        
        adv_transition_data = {
            "state": transition_data["state"],
            "avail_actions": transition_data["avail_actions"],
            "obs": current_obs
        }
        adv_batch.update(adv_transition_data, ts=t)
        if getattr(args, "action_selector", "epsilon_greedy") == "gumbel":
            current_action, hidden_states_ = model.select_actions(adv_batch, t_ep=t, t_env=t_env, test_mode=test_mode, explore=(not test_mode), hidden_states=hidden_states)
        else:
            current_action, hidden_states_ = model.select_actions(adv_batch, t_ep=t, t_env=t_env, test_mode=test_mode, hidden_states=hidden_states)
        current_action=current_action.detach()

        temp_action=current_action.clone().detach().requires_grad_(True)
        #current_obs_batch = current_obs.reshape(1, 1, -1).detach()
        for j in range(niters_a):
            critic_out_adv, critic_hidden_states_ = learner.critic(current_obs,temp_action,critic_hidden_states)
            if args.learner=="maddpg_learner":
                mix_value_adv=critic_out_adv
            else:
                mix_value_adv = learner.mixer(critic_out_adv.view(batch.batch_size, -1, 1), current_obs_batch)
            #mix_value_adv = learner.mixer(critic_out_adv.view(self.batch.batch_size, -1, 1), self.batch["state"][:, self.t:self.t + 1])
            #self.batch["state"]这里好像有问题
            distance = torch.norm(current_action - temp_action, p=2)
            loss = (-mix_value_adv.sum()*0.01+distance*0.99)
            #print("current_action1",j,current_action)
            #print("temp_action2",temp_action)
            #loss = -mix_value_adv.sum()
            #print("loss_j",j,loss)
            loss.backward()
            learner.critic_optimiser.zero_grad()
            #计算扰动动作
            grad_adv_action = temp_action.grad
            #print("grad_adv_actions",grad_adv_action)
            with torch.no_grad():
                adv_actions_update_all = temp_action + step_size_action * grad_adv_action.sign()
                delta_action_all = torch.clamp(adv_actions_update_all - current_action, -epsilon_action, epsilon_action)
                temp_action_all = current_action + delta_action_all
            temp_action=temp_action.detach()
            for idx in attacked_agent_id:
                temp_action[0][idx] = temp_action_all[0][idx]
            temp_action=temp_action.detach().requires_grad_(True)
        current_action=temp_action.detach().requires_grad_(True)

    return current_obs,current_action,hidden_states_,critic_hidden_states_

# elif self.args.attack_method == "joint_sa":
#     obs0=learner._build_inputs(self.batch, self.t).detach().requires_grad_(True)
#     #print("obs0",obs0)
#     #print("actions1",actions)
#     #攻击个数设置
#     attacked_agent_id =  random.sample(range(0, n_agents), self.args.Number_atta
#     current_obs,current_action,hidden_states_,critic_hidden_states_=attack_sa(self.args,self.mac,obs0,actions,learner,pre_transition_data,
#                                                                               self.batch,self.adv_batch,self.t,self.t_env,test_mode,n_agents,
#                                                                               self.critic_hidden_states,self.hidden_states,attacked_agent_
#     adv_transition_data = {
#         "state": pre_transition_data["state"],
#         "avail_actions": pre_transition_data["avail_actions"],
#         "obs": current_obs
#     }
#     self.adv_batch.update(adv_transition_data, ts=self
#     current_action=current_action.detach()
#     actions=current_action.clone()
#     self.critic_hidden_states=critic_hidden_states_
#     self.hidden_states = hidden_states_
#     #print("current_obs2",current_obs)
#     #print("actions2",actions)