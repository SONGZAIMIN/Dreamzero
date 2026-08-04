from __future__ import annotations
import torch

def official_masked_action_mse(prediction, target, real_action_dim=6):
    if prediction.shape != target.shape or prediction.shape[-1] != 32:
        raise ValueError(f"expected matching 32D action tensors, got {prediction.shape}, {target.shape}")
    action_mask=torch.zeros_like(prediction)
    action_mask[...,:real_action_dim]=1
    return (torch.nn.functional.mse_loss(prediction.float(),target.float(),reduction='none')*action_mask).mean(dim=-1)

def native_dreamzero_loss(head, latents, actions, state, embodiment_id, context, clip_feature, y, generator, cpu_generator=None):
    """Upstream WANPolicyHead flow objective on pre-encoded TRAIN tensors."""
    if latents.shape[2] != 5 or actions.shape[1:] != (16,32) or state.shape[1:] != (2,64):
        raise ValueError(f"bad Phase-3 contract: {latents.shape}, {actions.shape}, {state.shape}")
    latent_bfchw = latents.transpose(1,2)
    noise = torch.randn(latent_bfchw.shape, device=latents.device, dtype=latents.dtype, generator=generator)
    timestep_id = torch.randint(0, head.scheduler.num_train_timesteps, (latents.shape[0],5), generator=cpu_generator)
    block_ids = timestep_id[:,1:].reshape(latents.shape[0],2,2)
    block_ids[:,:,1:] = block_ids[:,:,:1]
    timestep_id = torch.cat([timestep_id[:,:1], block_ids.reshape(latents.shape[0],4)],dim=1)
    action_timestep_id = block_ids.repeat(1,1,4).reshape(latents.shape[0],16)
    timestep = head.scheduler.timesteps[timestep_id].to(latents.device)
    timestep_action = head.scheduler.timesteps[action_timestep_id].to(latents.device)
    noisy_latents = head.scheduler.add_noise(latent_bfchw.flatten(0,1),noise.flatten(0,1),timestep.flatten()).unflatten(0,(latents.shape[0],5))
    target = head.scheduler.training_target(latent_bfchw,noise,timestep).transpose(1,2)
    action_noise=torch.randn(actions.shape,device=actions.device,dtype=actions.dtype,generator=generator)
    noisy_actions=head.scheduler.add_noise(actions.flatten(0,1),action_noise.flatten(0,1),timestep_action.flatten()).unflatten(0,(actions.shape[0],16))
    action_target=head.scheduler.training_target(actions,action_noise,timestep_action)
    seq_len=5*(latents.shape[3]//2)*(latents.shape[4]//2)
    video_pred, action_pred = head.model(noisy_latents.transpose(1,2),timestep=timestep,context=context,seq_len=seq_len,
        y=y,clip_feature=clip_feature,action=noisy_actions,timestep_action=timestep_action,state=state,embodiment_id=embodiment_id,
        clean_x=latents)
    dynamics_per=torch.nn.functional.mse_loss(video_pred.float(),target.float(),reduction='none').mean(dim=(1,3,4))
    dynamics=(dynamics_per*head.scheduler.training_weight(timestep.flatten()).unflatten(0,(latents.shape[0],5)).to(latents.device)).mean()
    action_per=official_masked_action_mse(action_pred,action_target,real_action_dim=6)
    action_loss=(action_per*head.scheduler.training_weight(timestep_action.flatten()).unflatten(0,(actions.shape[0],16)).to(actions.device)).mean()
    loss=dynamics+action_loss
    return loss,{"dynamics_loss":dynamics.detach(),"action_loss":action_loss.detach(),"video_pred":video_pred.detach(),"action_pred":action_pred.detach(),"timestep":timestep.detach(),"timestep_action":timestep_action.detach()}
