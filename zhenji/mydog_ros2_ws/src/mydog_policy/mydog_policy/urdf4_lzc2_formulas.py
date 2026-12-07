# Copyright (c) 2026-2027 zh
"""URDF4 的路径与过渡公式，由 tools/urdf4_lzc2_export_runtime.py 从项目训练源码生成。"""

from dataclasses import asdict, dataclass
import math

import torch


# 来源：gait_clock.py


LEG_PHASE_OFFSETS = {"FL": 0.0, "RR": 0.0, "FR": 0.5, "RL": 0.5}


def leg_phase(clock_phase, leg_offsets):

    return torch.remainder(clock_phase.unsqueeze(1) + leg_offsets.unsqueeze(0), 1.0)


class CycleMean:






    def __init__(self, num_envs, width, steps, device):
        self.window = torch.zeros(num_envs, int(steps), width, device=device)
        self.head = 0

    def reset(self, env_ids):

        self.window[env_ids] = 0.0

    def push(self, value):
        self.head = (self.head + 1) % self.window.shape[1]
        self.window[:, self.head] = value

    def mean(self):
        return self.window.mean(dim=1)


# 来源：path_tracking.py


def wrap(angle):
    return torch.atan2(angle.sin(),angle.cos())


def rotate_xy(yaw,xy):
    c,s=yaw.cos(),yaw.sin()
    return torch.stack((c*xy[:,0]-s*xy[:,1],s*xy[:,0]+c*xy[:,1]),1)


@dataclass
class PathGains:
    cross_gain:float=.8
    cross_damping:float=.2
    heading_gain:float=2.5
    yaw_damping:float=0.
    lateral_limit_m_s:float=.04
    yaw_limit_rad_s:float=.15
    filter_tau_s:float=.5
    update_period_s:float=.10
    lateral_acceleration:float=.15
    yaw_acceleration:float=.8
    arc_along_gain:float=1.2
    arc_speed_damping:float=.2
    along_limit_m_s:float=.06
    straight_along_gain:float=0.
    straight_speed_damping:float=0.
    arc_left_bias:tuple=(0.,0.,0.)
    arc_right_bias:tuple=(0.,0.,0.)
    transverse_cross_gain:float=0.
    nonforward_heading_integral_gain:float=0.
    heading_integral_limit_rad_s:float=.10
    output_yaw_limit_rad_s:float=.40
    left_command_scale:float=1.
    turn_position_gain:float=0.
    nonforward_yaw_limit_rad_s:float=0.
    output_lateral_limit_m_s:float=.10
    forward_heading_integral_gain:float=0.


class PlanarPathController:
    def __init__(self,num_envs,dt,device,mode=2,gains=None):
        self.n,self.dt,self.device=num_envs,float(dt),device
        self.gains=gains
        self.mode=torch.as_tensor(mode,device=device).expand(num_envs).clone()
        self.reference_xy=torch.zeros(num_envs,2,device=device)
        self.reference_yaw=torch.zeros(num_envs,device=device)
        self.reference_yaw_rate=torch.zeros_like(self.reference_yaw)
        self.filtered_yaw=torch.zeros_like(self.reference_yaw)
        self.filtered_reference_yaw=torch.zeros_like(self.reference_yaw)
        self.filtered_rate=torch.zeros_like(self.reference_yaw)
        self.filtered_velocity=torch.zeros_like(self.reference_xy)
        self.last_external=torch.zeros(num_envs,3,device=device)
        self.output=torch.zeros_like(self.last_external)
        self.desired=torch.zeros_like(self.output)
        self.cross_error=torch.zeros_like(self.reference_yaw)
        self.heading_error=torch.zeros_like(self.reference_yaw)
        self.heading_integral=torch.zeros_like(self.reference_yaw)
        self.steps=0
        self.initialized=False

    def reset(self,position,yaw):
        self.reference_xy.copy_(position);self.reference_yaw.copy_(yaw)
        self.reference_yaw_rate.zero_()
        self.filtered_yaw.copy_(yaw);self.filtered_velocity.zero_();self.filtered_rate.zero_()
        self.filtered_reference_yaw.copy_(yaw)
        self.output.zero_();self.desired.zero_();self.last_external.zero_()
        self.cross_error.zero_();self.heading_error.zero_()
        self.heading_integral.zero_()
        self.steps=0;self.initialized=True

    def reset_ids(self,ids,position,yaw):

        self.reference_xy[ids]=position;self.reference_yaw[ids]=yaw
        self.filtered_yaw[ids]=yaw;self.filtered_reference_yaw[ids]=yaw
        for value in (self.reference_yaw_rate,self.filtered_rate,self.filtered_velocity,
                      self.last_external,self.output,self.desired,self.cross_error,
                      self.heading_error,self.heading_integral):value[ids]=0.
        self.initialized=True

    def update(self,external,position,yaw,velocity_world,yaw_rate):
        if not bool(torch.isfinite(torch.cat((external,position,yaw[:,None],velocity_world,yaw_rate[:,None]),1)).all()):
            raise ValueError('Path inputs contain NaN or Inf')
        if not self.initialized:self.reset(position,yaw)
        g=self.gains;dt=self.dt
        moving=external[:,:2].norm(dim=1)>.02
        previous=self.last_external[:,:2].norm(dim=1)>.02
        unit=external[:,:2]/external[:,:2].norm(dim=1,keepdim=True).clamp(min=1.e-6)
        old_unit=self.last_external[:,:2]/self.last_external[:,:2].norm(dim=1,keepdim=True).clamp(min=1.e-6)
        changed=(moving&~previous)|(((unit*old_unit).sum(1)<.98)&moving&previous)|((external[:,2]-self.last_external[:,2]).abs()>.02)
        self.reference_xy[changed]=position[changed]
        alpha=dt/(g.filter_tau_s+dt)
        self.filtered_yaw+=alpha*wrap(yaw-self.filtered_yaw)
        self.filtered_reference_yaw+=alpha*wrap(self.reference_yaw-self.filtered_reference_yaw)
        self.filtered_rate+=alpha*(yaw_rate-self.filtered_rate)
        self.filtered_velocity+=alpha*(velocity_world-self.filtered_velocity)
        world_target=rotate_xy(self.reference_yaw,external[:,:2])
        tangent=world_target/world_target.norm(dim=1,keepdim=True).clamp(min=1.e-6)
        normal=torch.stack((-tangent[:,1],tangent[:,0]),1)
        self.cross_error=((position-self.reference_xy)*normal).sum(1)
        stationary_turn=~moving&(external[:,2].abs()>.02)
        self.cross_error=torch.where(stationary_turn,(position-self.reference_xy).norm(dim=1),self.cross_error)
        self.heading_error=wrap(self.filtered_reference_yaw-self.filtered_yaw)
        pure_forward=(external[:,0]>.02)&(external[:,1].abs()<1.e-6)&(external[:,2].abs()<1.e-6)
        integrating=(self.mode>0)&(~pure_forward|(g.forward_heading_integral_gain>0))&((external.abs().sum(1)>.02))


        saturated=(self.output[:,2].abs()>=g.output_yaw_limit_rad_s-1.e-5)&(self.output[:,2]*self.heading_error>0)
        integral_gain=torch.where(pure_forward,g.forward_heading_integral_gain,g.nonforward_heading_integral_gain)
        self.heading_integral+=integral_gain*self.heading_error*dt*(integrating&~saturated).float()
        self.heading_integral.clamp_(-g.heading_integral_limit_rad_s,g.heading_integral_limit_rad_s)
        self.heading_integral[~integrating]=0.
        self.reference_yaw_rate+=(external[:,2]-self.reference_yaw_rate).clamp(-g.yaw_acceleration*dt,g.yaw_acceleration*dt)
        if self.steps%max(1,round(g.update_period_s/dt))==0 or bool(changed.any()):
            transverse=(external[:,2].abs()<.02)&((external[:,0]<=0)|(external[:,1].abs()>.02))
            cross_gain=torch.where(transverse,g.transverse_cross_gain if g.transverse_cross_gain>0 else g.cross_gain,g.cross_gain)
            cross=(-cross_gain*self.cross_error-g.cross_damping*(self.filtered_velocity*normal).sum(1)).clamp(-g.lateral_limit_m_s,g.lateral_limit_m_s)


            along_error=((position-self.reference_xy)*tangent).sum(1)
            along_speed=((self.filtered_velocity-world_target)*tangent).sum(1)
            arc=external[:,2].abs()>.02
            forward=(external[:,0]>0)&(external[:,1].abs()<1.e-6)
            along=-(torch.where(arc,g.arc_along_gain,torch.where(forward,g.straight_along_gain,0.))*along_error+
                torch.where(arc,g.arc_speed_damping,torch.where(forward,g.straight_speed_damping,0.))*along_speed)
            along=along.clamp(-g.along_limit_m_s,g.along_limit_m_s)
            current_yaw=self.filtered_yaw+wrap(self.reference_yaw-self.filtered_reference_yaw)


            current_yaw=torch.where(arc,self.reference_yaw,current_yaw)
            position_gate=torch.where(arc,(1-self.heading_error.abs()/.10).clamp(0,1),torch.ones_like(arc,dtype=external.dtype))
            corrected=rotate_xy(-current_yaw,world_target+(normal*cross[:,None]+tangent*along[:,None])*position_gate[:,None])
            turn_in_place=~moving&(external[:,2].abs()>.02)
            hold=-g.turn_position_gain*(position-self.reference_xy)
            hold*= (g.lateral_limit_m_s/hold.norm(dim=1).clamp(min=g.lateral_limit_m_s))[:,None]
            corrected=torch.where(turn_in_place[:,None],rotate_xy(-current_yaw,hold),corrected)
            turn_limit=torch.where(pure_forward,g.yaw_limit_rad_s,
                g.nonforward_yaw_limit_rad_s if g.nonforward_yaw_limit_rad_s>0 else g.yaw_limit_rad_s)
            turn=g.heading_gain*self.heading_error+self.heading_integral-g.yaw_damping*(self.filtered_rate-self.reference_yaw_rate)
            turn=torch.maximum(torch.minimum(turn,turn_limit),-turn_limit)
            self.desired[:,:2]=torch.where((self.mode==2)[:,None],corrected,external[:,:2])
            self.desired[:,2]=self.reference_yaw_rate+torch.where(self.mode>0,turn,torch.zeros_like(turn))


            load=(external[:,0]/.22).clamp(0,1)*(external[:,2].abs()/.30).clamp(0,1)*(self.mode==2).float()
            bias=torch.where((external[:,2]>0)[:,None],external.new_tensor(g.arc_left_bias)[None],external.new_tensor(g.arc_right_bias)[None])*load[:,None]
            bias[:,2]*=(self.reference_yaw_rate.abs()/external[:,2].abs().clamp(min=.02)).clamp(max=1)
            self.desired+=bias
            pure_left=(external[:,0].abs()<1.e-6)&(external[:,1]>.02)&(external[:,2].abs()<1.e-6)&(self.mode==2)
            self.desired[pure_left,1]*=g.left_command_scale
            scale=(g.output_lateral_limit_m_s/self.desired[:,1].abs().clamp(min=g.output_lateral_limit_m_s)).clamp(max=1.)
            self.desired[:,:2]*=scale[:,None]
        limit=external.new_tensor([g.lateral_acceleration,g.lateral_acceleration,g.yaw_acceleration])*dt
        self.output+=(self.desired-self.output).clamp(-limit,limit)


        self.output[:,0]=self.desired[:,0]
        self.output[:,1].clamp_(-g.output_lateral_limit_m_s,g.output_lateral_limit_m_s);self.output[:,2].clamp_(-g.output_yaw_limit_rad_s,g.output_yaw_limit_rad_s)
        self.output[self.mode==0]=external[self.mode==0]
        stopped=~moving&(external[:,2].abs()<.02)
        self.output[stopped]=0.;self.desired[stopped]=0.
        self.reference_xy+=world_target*dt
        reference_rate=torch.where(self.mode==0,external[:,2],self.reference_yaw_rate)
        self.reference_yaw=wrap(self.reference_yaw+reference_rate*dt)
        self.last_external.copy_(external);self.steps+=1
        return self.output.clone()

    def metadata(self):
        return dict(gains=asdict(self.gains),frame='fixed route-start frame',
            reference_heading='integral of slew-limited external yaw only',modes=['off','heading','path'])


# 来源：amp_v3_env.py


class V3PathController(PlanarPathController):
    def update(self,external,position,yaw,velocity_world,yaw_rate):
        stop=(external.abs().sum(1)<.001)&(self.last_external.abs().sum(1)>=.001)
        if bool(stop.any()):self.reset_ids(stop.nonzero().flatten(),position[stop],yaw[stop])
        moving=(external[:,:2].norm(dim=1)>.02)&(external[:,2].abs()<.02)
        tangent=rotate_xy(self.reference_yaw,external[:,:2]);tangent/=tangent.norm(dim=1,keepdim=True).clamp(min=1e-6)
        self.reference_xy+=(((position-self.reference_xy)*tangent).sum(1)*moving.float())[:,None]*tangent
        return super().update(external,position,yaw,velocity_world,yaw_rate)


# 来源：amp_v4_env.py


class V4PathController(V3PathController):
    def __init__(self,*args,speed_enabled=False,speed_settings=None,**kwargs):
        super().__init__(*args,**kwargs);self.speed_enabled=speed_enabled;self.speed_settings=speed_settings
        self.speed_integral=torch.zeros(self.n,device=self.device);self.speed_bias=torch.zeros_like(self.speed_integral)
        self.speed_applied=torch.zeros(self.n,2,device=self.device);self.command_output=torch.zeros(self.n,3,device=self.device)
        self.cross_yaw=torch.zeros(self.n,device=self.device)

    def reset_ids(self,ids,position,yaw):
        super().reset_ids(ids,position,yaw)
        self.speed_integral[ids]=0.;self.speed_bias[ids]=0.;self.speed_applied[ids]=0.;self.command_output[ids]=0.
        self.cross_yaw[ids]=0.

    def update(self,external,position,yaw,velocity_world,yaw_rate):
        output=super().update(external,position,yaw,velocity_world,yaw_rate)
        if not self.speed_enabled:self.speed_applied.zero_();self.command_output.copy_(output);return output
        c=self.speed_settings;active=(external[:,0]>.35)&(external[:,1:].abs().sum(1)<.001)
        parallel=rotate_xy(-self.reference_yaw,self.filtered_velocity)[:,0];error=external[:,0]-parallel
        limit=c['correction_limit'];saturated=(self.speed_bias.abs()>=limit-1e-6)&(self.speed_bias*error>0)
        self.speed_integral+=c['integral']*error*self.dt*(active&~saturated).float();self.speed_integral.clamp_(-limit,limit)
        self.speed_integral[~active]=0.
        desired=(c['proportional']*error+self.speed_integral).clamp(-limit,limit)*active.float()
        step=c['correction_acceleration']*self.dt;self.speed_bias+=(desired-self.speed_bias).clamp(-step,step)
        stopped=external.abs().sum(1)<.001;self.speed_bias[stopped]=0.



        desired_yaw=(-2.*self.cross_error).clamp(-.12,.12)*active.float()
        self.cross_yaw+=(desired_yaw-self.cross_yaw).clamp(-self.gains.yaw_acceleration*self.dt,self.gains.yaw_acceleration*self.dt)
        self.cross_yaw[stopped]=0.
        output[:,2]=(output[:,2]+self.cross_yaw).clamp(-self.gains.output_yaw_limit_rad_s,self.gains.output_yaw_limit_rad_s)
        along=torch.stack((self.speed_bias,torch.zeros_like(self.speed_bias)),1)
        correction=rotate_xy(self.reference_yaw-yaw,along);before=output[:,:2].clone();output[:,:2]+=correction
        output[:,0].clamp_(-.45,c['output_x_limit']);output[:,1].clamp_(-.30,.30)
        self.speed_applied[:]=output[:,:2]-before;self.command_output.copy_(output)
        return output


# 来源：amp_rough_env.py


class RoughPathController(V4PathController):
    def __init__(self, *args, rough_mask, rough_cfg, **kwargs):
        super().__init__(*args, **kwargs)
        self.rough_mask = rough_mask
        self.rough_cfg = rough_cfg
        self.rough_yaw = torch.zeros_like(self.cross_yaw)

    def reset_ids(self, ids, position, yaw):
        super().reset_ids(ids, position, yaw)
        self.rough_yaw[ids] = 0.

    def update(self, external, position, yaw, velocity_world, yaw_rate):
        output = super().update(external, position, yaw, velocity_world, yaw_rate)
        fast = (external[:, 0] > .35) & (external[:, 1:].abs().sum(1) < .001) & self.rough_mask
        lateral_velocity = rotate_xy(-self.reference_yaw, self.filtered_velocity)[:, 1]
        cfg = self.rough_cfg
        correction = -cfg.fast_cross_yaw_gain * self.cross_error - cfg.fast_cross_yaw_damping * lateral_velocity
        desired = correction.clamp(-cfg.fast_cross_yaw_limit, cfg.fast_cross_yaw_limit) * fast
        step = self.gains.yaw_acceleration * self.dt
        self.rough_yaw += (desired - self.rough_yaw).clamp(-step, step)
        self.rough_yaw[external.abs().sum(1) < .001] = 0.
        limit = self.gains.output_yaw_limit_rad_s
        output[:, 2] = (output[:, 2] + self.rough_yaw).clamp(-limit, limit)
        self.command_output.copy_(output)
        return output


# 来源：amp_cts_env.py


def yaw_from_quat(q):
    x,y,z,w=q.unbind(-1)
    return torch.atan2(2*(w*z+x*y),1-2*(y*y+z*z))


# 来源：amp_transition_env.py


class TransitionPathController(RoughPathController):


    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.release_speed_bias = torch.zeros(self.n, device=self.device, dtype=torch.bool)
        self.speed_release = torch.zeros_like(self.speed_bias)
        self.entry_bias_cap = torch.full_like(self.speed_bias, float('inf'))
        self.track_transition = torch.zeros_like(self.release_speed_bias)
        self.route_yaw = torch.zeros_like(self.speed_bias)
        self.transition_steering = None

    def reset_ids(self, ids, position, yaw):
        super().reset_ids(ids, position, yaw)
        self.release_speed_bias[ids] = False
        self.speed_release[ids] = 0.
        self.entry_bias_cap[ids] = float('inf')
        self.track_transition[ids] = False
        self.route_yaw[ids] = 0.

    def update(self, external, position, yaw, velocity_world, yaw_rate):
        self.speed_integral[self.release_speed_bias] *= .85
        self.speed_integral[:] = torch.minimum(self.speed_integral, self.entry_bias_cap)
        output = super().update(external, position, yaw, velocity_world, yaw_rate)


        step = self.dt / .22
        desired = self.release_speed_bias.float()
        self.speed_release += (desired - self.speed_release).clamp(-step, step)
        bias_excess = (self.speed_bias - self.entry_bias_cap).clamp(min=0.)
        self.speed_bias -= bias_excess
        along = torch.stack((bias_excess, torch.zeros_like(bias_excess)), 1)
        capped = rotate_xy(self.reference_yaw - yaw, along)
        removed = capped + self.speed_release[:, None] * (self.speed_applied - capped)
        output[:, :2] -= removed
        self.speed_applied -= removed
        if self.transition_steering is not None:
            gain, damping = self.transition_steering
            cross_velocity = rotate_xy(-self.reference_yaw, self.filtered_velocity)[:, 1]
            target = (-gain*self.cross_error - damping*cross_velocity).clamp(-.12, .12)
            desired = torch.where(self.track_transition, target, self.cross_yaw)
            yaw_step = self.gains.yaw_acceleration*self.dt
            self.route_yaw += (desired-self.route_yaw).clamp(-yaw_step, yaw_step)
            limit = self.gains.output_yaw_limit_rad_s
            output[:, 2] = (output[:, 2]-self.cross_yaw+self.route_yaw).clamp(-limit, limit)
        self.command_output.copy_(output)
        return output


class LateralDirectionTracking:
    """在纯横移开始时锁定参考直线，分别收敛前后速度与位置。"""

    def __init__(self, positions, longitudinal_brake_accel_m_s2, position_gain, velocity_damping, correction_limit_m_s):
        self.origin = torch.zeros_like(positions)
        self.heading = positions.new_zeros(len(positions))
        self.active = torch.zeros(len(positions), dtype=torch.bool, device=positions.device)
        self.brake_accel = longitudinal_brake_accel_m_s2
        self.position_gain = position_gain
        self.velocity_damping = velocity_damping
        self.correction_limit = correction_limit_m_s

    def ramp(self, target, start, elapsed, external):
        lateral = (target[:, 0].abs() < .001) & (target[:, 1].abs() > .02) & (target[:, 2].abs() < .001)
        duration = 1.5 * start[:, 0].abs() / self.brake_accel
        progress = (elapsed / duration.clamp(min=1.e-6)).clamp(0., 1.)
        blend = progress.square() * (3. - 2. * progress)
        forward = start[:, 0] * (1. - blend)
        linear_switch = lateral & (start[:, 2].abs() < .02)
        external[:, 0] = torch.where(linear_switch, forward, external[:, 0])
        return lateral

    def update(self, lateral, position, reference_yaw, yaw, world_velocity, external, commands):
        entering = lateral & ~self.active
        self.origin[entering] = position[entering]
        self.heading[entering] = reference_yaw[entering]
        self.active.copy_(lateral)
        forward = torch.stack((self.heading.cos(), self.heading.sin()), dim=1)
        cross = ((position - self.origin) * forward).sum(dim=1)
        drift = (world_velocity * forward).sum(dim=1)
        correction = (-self.position_gain*cross - self.velocity_damping*drift).clamp(
            min=-self.correction_limit, max=self.correction_limit)
        in_route = rotate_xy(yaw - self.heading, commands[:, :2])
        in_route[:, 0] = external[:, 0] + correction
        return torch.where(lateral[:, None], rotate_xy(self.heading - yaw, in_route), commands[:, :2])

    def reset(self, ids):
        self.active[ids] = False


class SettledDiagonalSupport:
    """用足部承重和水平速度确认对角支撑已踩稳。"""

    def __init__(self, motion_clock, foot_legs, dt, max_foot_speed_m_s, min_normal_force_n, dwell_s, recent_touchdown_s):
        self.slots = [[foot_legs.index(leg) for leg in pair] for pair in (('FL', 'RR'), ('FR', 'RL'))]
        self.max_foot_speed_sq = max_foot_speed_m_s ** 2
        self.min_normal_force_n = min_normal_force_n
        self.dwell_steps = round(dwell_s / dt)
        self.recent_steps = round(recent_touchdown_s / dt)
        self.steps = torch.zeros((len(motion_clock), 2), device=motion_clock.device, dtype=torch.long)
        self.decisions = self.steps.new_zeros(2)
        self.previous_contact = torch.zeros_like(self.steps, dtype=torch.bool)
        self.contact_age = torch.full_like(self.steps, self.recent_steps + 1)

    def update(self, contact, velocity_xy, load, eligible):
        diagonal_contact = contact[:, self.slots].all(dim=-1)
        touchdown = diagonal_contact & ~self.previous_contact
        self.contact_age[:] = torch.where(touchdown, 0, (self.contact_age + 1).clamp(max=self.recent_steps + 1))
        self.previous_contact.copy_(diagonal_contact)
        planted = contact & (load >= self.min_normal_force_n)
        planted &= velocity_xy.square().sum(dim=-1) <= self.max_foot_speed_sq
        supported = planted[:, self.slots].all(dim=-1)
        self.steps[:] = torch.where(supported, (self.steps + 1).clamp(max=self.dwell_steps), 0)
        recent = self.contact_age <= self.recent_steps
        settled = ((self.steps >= self.dwell_steps) & recent).any(dim=1)
        self.decisions[0] += (eligible & settled).sum()
        self.decisions[1] += (eligible & ~settled).sum()
        return settled

    def reset(self, ids):
        self.steps[ids] = 0
        self.previous_contact[ids] = False
        self.contact_age[ids] = self.recent_steps + 1


class LoadedSwingRecovery:
    """检测后脚在摆动期拖滑，并记录短时恢复窗口。"""

    def __init__(self, clock, foot_legs, dt, min_foot_speed_m_s, min_normal_force_n, dwell_s, hold_s, forward_cap_m_s, min_drag_distance_m):
        self.slots = [foot_legs.index(leg) for leg in ('RL', 'RR')]
        self.min_speed = min_foot_speed_m_s
        self.min_distance = min_drag_distance_m
        self.dt = dt
        self.min_load = min_normal_force_n
        self.dwell = round(dwell_s / dt)
        self.hold_steps = round(hold_s / dt)
        self.forward_cap = forward_cap_m_s
        self.count = torch.zeros((len(clock), 2), dtype=torch.long, device=clock.device)
        self.remaining = self.count.new_zeros(len(clock))
        self.distance = clock.new_zeros((len(clock), 2))

    def update(self, active, contact, stance, velocity_xy, load):
        speed = velocity_xy[:, self.slots].norm(dim=-1)
        loaded_swing = (contact & ~stance & (load >= self.min_load))[:, self.slots]
        dragging = loaded_swing & (speed > self.min_speed) & active[:, None]
        self.count[:] = torch.where(dragging, (self.count+1).clamp(max=self.dwell), 0)
        self.distance[:] = torch.where(dragging, self.distance + speed*self.dt, 0.)
        event = ((self.count >= self.dwell) & (self.distance >= self.min_distance)).any(dim=1)
        self.remaining[:] = torch.where(event, self.hold_steps, (self.remaining-1).clamp(min=0))
        self.remaining *= active
        return self.remaining > 0

    def reset(self, ids):
        self.count[ids] = 0
        self.remaining[ids] = 0
        self.distance[ids] = 0.


class TransitionFormulas:

    """仅依赖张量状态的过渡控制共享方法。"""

    # 来源：urdf4_omni_env.py 中的 Urdf4OmniRobot

    def _leg_phase(self):
        return leg_phase(self._clock_phase(), self.leg_offsets)

    def _frame(self, gyro, gravity, joint_position, joint_velocity, yaw_error_mean):
        scales = self.obs_scales
        angle = 2.0 * math.pi * self._clock_phase()
        return torch.cat(
            (
                gyro * scales.ang_vel,
                gravity,
                self.commands[:, :3] * self.commands_scale,
                (joint_position - self.default_dof_pos) * scales.dof_pos,
                joint_velocity * scales.dof_vel,
                self.actions,
                torch.stack((torch.sin(angle), torch.cos(angle)), dim=1),


                yaw_error_mean * scales.yaw_rate_error_mean,
            ),
            dim=1,
        )

    # 来源：amp_cts_env.py 中的 Urdf4AMPCTSRobot

    def _scheduled_stance(self):
        return (self._leg_phase()<self._stance_ratio()[:,None])|~self.gait_enabled[:,None]

    # 来源：amp_v3_env.py 中的 Urdf4AMPV3Robot

    def _select_reference(self,command):
        scale=command.new_tensor([.5,.2,.8]);distance=torch.cdist(command/scale,self.reference_commands/scale)
        moving=command.abs().sum(1)>.001;zero=self.reference_commands.abs().sum(1)<1e-6
        distance=distance+moving[:,None]*zero[None,:]*1.e6
        return distance.argmin(1)

    def _stance_ratio(self):return self.reference_duties[self.reference_id].clamp(.52,.80)

    # 来源：amp_transition_env.py 中的 Urdf4AMPTransitionRobot

    def _init_transition_control(self):
        self.transition_goal = torch.zeros_like(self.target_commands)
        self.transition_ready_time = torch.zeros_like(self.command_elapsed)
        self.handoff_ready = torch.zeros_like(self.cold_start)
        self.ramp_wait = torch.zeros_like(self.command_elapsed)
        self.ramp_pending = torch.zeros_like(self.cold_start)
        self.acceleration_bias_limit = .08
        self.transition_control = self.cfg.transition_control
        control = self.transition_control
        self.torque_burst = control['torque_burst'] if 'torque_burst' in control else None
        self.settled_handoff = None
        if 'settled_handoff' in control:
            self.settled_handoff = SettledDiagonalSupport(
                self.motion_phase, self.foot_legs, self.dt, **control['settled_handoff'])
        self.lateral_tracking = None
        if 'lateral_direction_tracking' in control:
            self.lateral_tracking = LateralDirectionTracking(
                self.target_commands[:, :2], **control['lateral_direction_tracking'])
        self.drag_recovery = None
        if 'drag_recovery' in control:
            self.drag_recovery = LoadedSwingRecovery(
                self.motion_phase, self.foot_legs, self.dt, **control['drag_recovery'])
        if self.torque_burst is not None:
            burst = self.torque_burst
            if not (0. < burst['peak_nm'] <= 17. and 0. < burst['half_width_cycles'] <= .12):
                raise ValueError('Transition torque burst must stay within 17 Nm and 0.12 cycles per side')
        if self.transition_control is not None:
            self.acceleration_bias_limit = self.transition_control['acceleration_bias_m_s']
            self.path.transition_steering = (self.transition_control['cross_gain'], self.transition_control['cross_damping'])
            if 'contact_phase_gain_hz' in self.transition_control:
                self.contact_phase = self._reference_touchdown_phases()
                self.cadence_foot_slots = [self.foot_legs.index(leg) for leg in ('FL', 'FR', 'RL', 'RR')]
                self.last_diagonal = torch.zeros(self.num_envs, 2, dtype=torch.bool, device=self.device)
                self.cadence_correction = torch.zeros_like(self.motion_frequency)

    def _contact_cadence(self, contact, active, reference):
        fl, fr, rl, rr = contact[:, self.cadence_foot_slots].unbind(1)
        loaded = torch.stack((fl & rr, fr & rl), 1)
        touchdown = loaded & ~self.last_diagonal
        self.last_diagonal.copy_(loaded)
        error = self.contact_phase[reference] - self.motion_phase[:, None]
        offset = torch.as_tensor(self.transition_control['contact_phase_offset_cycles'],
                                 device=error.device, dtype=error.dtype)
        error += offset.reshape(-1, 1)
        error = torch.remainder(error+.5, 1.)-.5
        useful = touchdown & (error.abs() < .18) & active[:, None]
        update = useful.any(1)
        desired = (error*useful).sum(1)/useful.sum(1).clamp(min=1)
        desired *= self.transition_control['contact_phase_gain_hz']
        self.cadence_correction *= 1-self.dt/.32
        self.cadence_correction[update] = desired[update].clamp(-.18, .18)
        return self.cadence_correction * active

    @staticmethod
    def _pure_fast(command):
        return (command[:, 0] > .35) & (command[:, 1:].abs().sum(1) < .001)

    def _command_ramp(self, target_fast, start_fast, from_stop):
        ramp = torch.where(from_stop, 1.0, 1.15)
        control = self.transition_control
        ramp = torch.where(start_fast, control['brake_s'], ramp)
        ramp = torch.where(target_fast, control['accelerate_s'], ramp)
        return torch.where(target_fast & from_stop, self.cfg.commands.fast_ramp_s, ramp)

    def _transition_torque_cap(self, steady_cap):
        burst = self.torque_burst
        target, start = self.target_commands, self.command_start
        target_fast, start_fast = self._pure_fast(target), self._pure_fast(start)
        ramp = self._command_ramp(target_fast, start_fast, start.abs().sum(1) < .001)
        pure = (start[:, 1:].abs() + target[:, 1:].abs()).sum(1) < .001
        active = pure & (target_fast ^ start_fast) & self.gait_enabled & ~self.ramp_pending
        active &= (start[:, 0] > .02) & (target[:, 0] > .02)


        phase = torch.remainder(self.motion_phase - burst['phase_cycles'] + .25, .50) - .25
        phase_weight = (1.-phase.abs()/burst['half_width_cycles']).clamp(0., 1.)
        fade = (torch.minimum(self.command_elapsed, ramp-self.command_elapsed)/.12).clamp(0., 1.)
        blend = phase_weight.square() * (3.-2.*phase_weight) * fade * active
        return steady_cap + max(0., burst['peak_nm']-steady_cap)*blend

    def _update_transition_command(self):
        target = self.target_commands
        changed = (target - self.previous_target).abs().amax(1) > 1.e-6
        self.command_start[changed] = self.external_commands[changed]
        self.command_elapsed[changed] = 0.
        self.previous_target[changed] = target[changed]
        self.handoff_ready[changed] = False


        moving = target.abs().sum(1) > .001
        quiet = (self.projected_gravity[:, 2] < -.995) & (self.base_ang_vel.norm(dim=1) < .35)
        quiet &= (self.base_lin_vel.norm(dim=1) < .06) & (self.get_foot_contact_mask().sum(1) == 4)
        self.transition_ready_time = torch.where(quiet, self.transition_ready_time + self.dt, 0.)
        settling = self.cold_start & ((self.episode_steps * self.dt < .28) | (self.transition_ready_time < .12))
        self.cold_start &= settling
        target_fast = self._pure_fast(target)
        start_fast = self._pure_fast(self.command_start)
        from_stop = self.command_start.abs().sum(1) < .001
        control = self.transition_control
        if 'ramp_start_phase' in control:
            moving_forward = (self.command_start[:, 0] > .02) & (target[:, 0] > .02)
            pure = (self.command_start[:, 1:].abs() + target[:, 1:].abs()).sum(1) < .001
            changing_gear = (target_fast ^ start_fast) & moving_forward & pure
            self.ramp_wait[changed] = 0.
            self.ramp_pending[changed] = changing_gear[changed]
            onset = torch.where(target_fast, control['ramp_start_phase'],
                                control['brake_start_phase'])
            phase_error = torch.remainder(self.motion_phase-onset+.25, .50) - .25
            self.ramp_wait += self.ramp_pending.float()*self.dt
            self.ramp_pending &= (phase_error.abs() > .023) & (self.ramp_wait < .28)
        self.command_elapsed += (~settling & ~self.ramp_pending).float() * self.dt

        ramp = self._command_ramp(target_fast, start_fast, from_stop)
        u = (self.command_elapsed / ramp).clamp(0, 1)
        blend = u.square() * (3 - 2 * u)
        if 'ramp_waypoint_m_s' in control:


            start = self.command_start[:, 0]
            middle = control['ramp_waypoint_m_s']
            waypoint = ((middle-start)/(target[:, 0]-start).clamp(min=.01)).clamp(0, 1)
            first = control['ramp_waypoint_fraction']
            pause_end = first + control['ramp_waypoint_hold_s']/ramp
            entry = (u/first).clamp(0, 1)
            exit = ((u-pause_end)/(1-pause_end)).clamp(0, 1)
            staged = waypoint*entry.square()*(3-2*entry) + (1-waypoint)*exit.square()*(3-2*exit)
            use_waypoint = target_fast & ~start_fast & ~from_stop & (start < middle)
            blend = torch.where(use_waypoint, staged, blend)
        external = self.command_start + (target - self.command_start) * blend[:, None]
        if self.lateral_tracking is not None:
            lateral = self.lateral_tracking.ramp(target, self.command_start, self.command_elapsed, external)
        self.external_commands[:] = torch.where(settling[:, None], 0., external)

        xy, yaw, velocity = self._localized_pose()
        along = rotate_xy(-self.path.reference_yaw, self.path.filtered_velocity)[:, 0]
        slow_entry = target_fast & ~start_fast & ~from_stop
        fast_exit = start_fast & ~target_fast


        goal = torch.where(moving[:, None], target, self.transition_goal)
        entry_goal = torch.minimum(self.external_commands[:, 0] + control['entry_goal_lead_m_s'], target[:, 0])
        contact = self.get_foot_contact_mask()
        contact_overlap = contact.sum(1) >= 3
        may_enter = slow_entry & (entry_goal > .35) & (along > .12)
        may_leave = fast_exit & (self.external_commands[:, 0] < .45) & (along < .45)
        eligible = may_enter | may_leave
        if self.transition_control is not None:



            phase = torch.remainder(self.motion_phase - control['handoff_phase'] + .25, .50) - .25
            in_overlap = phase.abs() < control['handoff_window']
            unblocked = self.command_elapsed > ramp + .20
            eligible &= in_overlap | unblocked
        if self.settled_handoff is not None or self.drag_recovery is not None:
            velocity_xy, load = self._handoff_foot_motion()
        if self.settled_handoff is not None:
            contact_overlap &= self.settled_handoff.update(
                contact, velocity_xy, load, contact_overlap & eligible & ~self.handoff_ready)
        self.handoff_ready |= contact_overlap & eligible
        entry_goal = torch.where(self.handoff_ready, entry_goal, entry_goal.clamp(max=.35))
        minimum_goal = torch.where(slow_entry, entry_goal, goal[:, 0])
        braking_goal = torch.maximum(self.external_commands[:, 0], along - .02)
        braking_goal = torch.minimum(braking_goal, self.command_start[:, 0])
        braking_goal = torch.where(self.handoff_ready, braking_goal, braking_goal.clamp(min=.45))
        goal[:, 0] = torch.where(fast_exit, torch.maximum(braking_goal, goal[:, 0]), minimum_goal)


        goal = torch.where((fast_exit & ~moving)[:, None], self.transition_goal, goal)
        if self.drag_recovery is not None:
            pure_forward = (target[:, 0] > .02) & (target[:, 1:].abs().sum(1) < .001)
            recovery_active = self.gait_enabled & pure_forward & (target_fast | start_fast)
            recovering = self.drag_recovery.update(
                recovery_active, contact, self._handoff_scheduled_stance(), velocity_xy, load)
            limit = self.drag_recovery.forward_cap
            goal[:, 0] = torch.where(recovering, goal[:, 0].clamp(max=limit), goal[:, 0])
        if 'coordination_goal_slew_m_s2' in control:


            coast = ((slow_entry | fast_exit) & (target[:, 0] > .02)
                     & (target[:, 1:].abs().sum(1) < .001))
            previous = self.transition_goal[:, 0]
            step = self.dt * control['coordination_goal_slew_m_s2']
            continuous = previous + (goal[:, 0]-previous).clamp(-step, step)
            goal[:, 0] = torch.where(coast, continuous, goal[:, 0])
        self.transition_goal[:] = goal

        reference = self._select_reference(goal)
        self.reference_id[:] = reference
        active = ~settling & (moving | (self.external_commands.abs().sum(1) > .001))
        self.gait_enabled[:] = ~settling & (self.external_commands.abs().sum(1) > .001)
        start_phase = active & ~self.phase_was_active
        phase_offset = self.reference_phase_offsets[reference]
        self.motion_phase[start_phase] = phase_offset[start_phase] % 1
        frequency = self.reference_frequencies[reference].clamp(1.8, 2.3)
        if 'coordination_fast_cadence' in control:
            load = ((goal[:, 0]-.35)/.10).clamp(0., 1.)
            load *= (goal[:, 1:].abs().sum(1) < .001)
            frequency *= 1. + (control['coordination_fast_cadence']-1.)*load
        if 'contact_phase_gain_hz' in control:
            correcting = active & (goal[:, 0] >= .38) & (goal[:, 1:].abs().sum(1) < .001)
            frequency += self._contact_cadence(contact, correcting, reference)
        self.motion_frequency[start_phase] = frequency[start_phase]
        self.motion_frequency += (frequency - self.motion_frequency).clamp(-.8*self.dt, .8*self.dt)
        self.motion_phase[:] = torch.remainder(self.motion_phase + self.motion_frequency*self.dt*active, 1.)
        self.motion_phase[~active] = 0.
        self.phase_was_active[:] = active

        self.path.release_speed_bias[:] = start_fast & (target[:, 0] < self.command_start[:, 0] - .02) & (u < 1.) & ~self.ramp_pending
        if self.drag_recovery is not None:
            self.path.release_speed_bias |= recovering
        if self.transition_control is not None:
            pure_forward = (target[:, 0] > .02) & (target[:, 1:].abs().sum(1) < .001)
            self.path.track_transition[:] = pure_forward & (slow_entry | fast_exit) & (self.command_elapsed < ramp + 3.)
        bias_cap = self.acceleration_bias_limit
        if 'settled_bias_m_s' in control:


            recovered = ((self.command_elapsed-ramp)/control['settled_bias_ramp_s']).clamp(0, 1)
            bias_cap = bias_cap + recovered*(control['settled_bias_m_s']-bias_cap)
        self.path.entry_bias_cap[:] = torch.where(slow_entry, bias_cap, float('inf'))
        gyro = self.obs_history[:, 0, 2] / self.obs_scales.ang_vel
        self.commands[:, :3] = self.path.update(self.external_commands, xy, yaw, velocity, gyro)
        if self.lateral_tracking is not None:
            # 弧线转横移时，等原转速指令及航向参考完成衰减，再锁定直线。
            lateral &= (self.external_commands[:, 2].abs() < .02) & (self.path.reference_yaw_rate.abs() < .02)
            self.commands[:, :2] = self.lateral_tracking.update(
                lateral, xy, self.path.reference_yaw, yaw, self.path.filtered_velocity,
                self.external_commands, self.commands)
        if self.drag_recovery is not None:
            self.commands[:, 0] = torch.where(recovering, self.commands[:, 0].clamp(max=limit), self.commands[:, 0])
        self.commands[settling, :3] = 0.
        self.heading_target[:] = self.path.reference_yaw
        self.heading_error[:] = wrap(self.heading_target - yaw_from_quat(self.root_states[:, 3:7]))
        self.public_heading_target[:] = wrap(self.path.reference_yaw + self.path_public_offset)
        self.yaw_drift += (~self.nominal_mask).float() * self.imu.gyro_bias[:, 2] * self.dt
        self.yaw_drift.clamp_(-.035, .035)
        self.recovery_left.sub_(self.dt).clamp_(min=0.)

    def _transition_amplitude(self):
        amplitude = self.external_commands.norm(dim=1) / self.transition_goal.norm(dim=1).clamp(min=1.e-6)
        if self.transition_control is not None and 'amplitude_min' in self.transition_control:
            during_handoff = self.path.track_transition & self.gait_enabled
            amplitude = torch.where(during_handoff, torch.maximum(amplitude, torch.as_tensor(
                self.transition_control['amplitude_min'], device=amplitude.device, dtype=amplitude.dtype)), amplitude)
        return amplitude.clamp(0, 1)
