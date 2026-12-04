"""Contact-based SO-101 kitting with the approved native-scale assets."""
import render_backend
import json,math
from pathlib import Path
import mujoco,numpy as np
from scipy.optimize import least_squares
ROOT=Path(__file__).resolve().parent
TASK=json.loads((ROOT/"task-v6.json").read_text())
JOINTS=["shoulder_pan","shoulder_lift","elbow_flex","wrist_flex","wrist_roll","gripper"]
class Kitting:
    def __init__(self):
        self.model=mujoco.MjModel.from_xml_path(str(ROOT/"assets/scene.xml"))
        self.data=mujoco.MjData(self.model);self.kin=mujoco.MjData(self.model)
        self.specs={o["id"]:o for o in TASK["objects"]}
        self.addresses={k:int(self.model.jnt_qposadr[self.model.joint("item_"+k+"_free").id]) for k in self.specs}
        self.bodies={k:self.model.body("item_"+k).id for k in self.specs}
        self.tcp=self.model.site("tcp").id;self.grip=self.model.body("gripper").id
        self.limits=self.model.actuator_ctrlrange.copy()
        self.renderers={}
    def reset(self,object_id="bottle",layout="C",seed=0,jitter=True):
        rng=np.random.default_rng(int(seed));self.object_id=object_id;self.spec=self.specs[object_id]
        self.layout=next(l for l in TASK["layouts"] if l["id"]==layout)
        mujoco.mj_resetData(self.model,self.data)
        self.data.qpos[:6]=[0,-.4,.8,.8,0,1.3];self.data.ctrl[:]=self.data.qpos[:6]
        parking=[[.51,-.16],[.51,-.045],[.51,.08],[.51,.205],[.51,.32]]
        self.yaw=float(rng.uniform(-np.deg2rad(35),np.deg2rad(35))) if jitter else 0.
        for i,(key,spec) in enumerate(self.specs.items()):
            xy=np.array(self.layout["xy"] if key==object_id else parking[i],dtype=float)
            yaw=self.yaw if key==object_id else 0.
            if key==object_id and jitter:xy+=rng.uniform(-.012,.012,2)
            base=np.array(spec["quat"],float);zrot=np.array([np.cos(yaw/2),0,0,np.sin(yaw/2)])
            quat=np.zeros(4);mujoco.mju_mulQuat(quat,zrot,base)
            mat=np.zeros(9);mujoco.mju_quat2Mat(mat,quat);rotation=mat.reshape(3,3)
            half=.5*np.abs(rotation)@np.array(spec["extent"])
            address=self.addresses[key]
            self.data.qpos[address:address+3]=[*xy,.004+half[2]+.001]
            self.data.qpos[address+3:address+7]=quat
        self.model.body_pos[self.model.body("active_marker").id]=[*self.layout["xy"],.0047]
        mujoco.mj_forward(self.model,self.data)
        for _ in range(250):mujoco.mj_step(self.model,self.data)
        self.initial={key:self.position(key) for key in self.specs}
        self.max_height=float(self.position()[2])
        self.max_spare_displacement=0.
        self.seed=int(seed)
        self._inspection_camera();mujoco.mj_forward(self.model,self.data)
        return self.parameters()
    def parameters(self):
        return {"object":self.object_id,"layout":self.layout["id"],"target_xyz":self.position().tolist(),"yaw_degrees":float(np.rad2deg(self.yaw)),"grasp_strategy":self.spec["strategy"],"task":TASK["task"],"seed":self.seed}
    def position(self,key=None):
        a=self.addresses[key or self.object_id];return self.data.qpos[a:a+3].copy()
    def state(self):return self.data.qpos[:6].copy()
    def observation(self,size=384):
        return {"observation.state":self.state().astype(np.float32),
                "observation.images.top":self.render("top",size,size),
                "observation.images.wrist":self.render("wrist_cam",size,size)}
    def _inspection_camera(self):
        look=self.position()+[0,0,.015];pos=look+[.21,-.26,.20]
        z=pos-look;z/=np.linalg.norm(z);x=np.cross([0.,0.,1.],z);x/=np.linalg.norm(x);y=np.cross(z,x)
        quat=np.zeros(4);mujoco.mju_mat2Quat(quat,np.column_stack([x,y,z]).ravel())
        camera=self.model.camera("inspection").id;self.model.cam_pos[camera]=pos;self.model.cam_quat[camera]=quat
        self.model.cam_fovy[camera]=34
    def render(self,camera="overview",width=960,height=640):
        shape=(width,height)
        if shape not in self.renderers:self.renderers[shape]=mujoco.Renderer(self.model,height,width)
        renderer=self.renderers[shape];opt=mujoco.MjvOption();opt.geomgroup[3:5]=0
        renderer.update_scene(self.data,camera=camera,scene_option=opt)
        return renderer.render().copy()
    def step(self,action):
        self.data.ctrl[:]=np.clip(action,*self.limits.T)
        for _ in range(25):mujoco.mj_step(self.model,self.data)
        self.max_height=max(self.max_height,float(self.position()[2]))
        self.max_spare_displacement=max(self.max_spare_displacement,max(float(np.linalg.norm(self.position(k)-v)) for k,v in self.initial.items() if k!=self.object_id))
    def ik(self,xyz,yaw,start=None):
        start=self.state()[:5] if start is None else np.asarray(start)[:5]
        xgoal=np.array([np.cos(yaw),np.sin(yaw),0])
        def residual(q):
            self.kin.qpos[:]=self.data.qpos;self.kin.qpos[:5]=q;mujoco.mj_kinematics(self.model,self.kin)
            rotation=self.kin.xmat[self.grip].reshape(3,3)
            return np.r_[8*(self.kin.site_xpos[self.tcp]-xyz),.30*(rotation[:,2]-[0,0,1]),.18*(rotation[:,0]-xgoal)]
        sol=least_squares(residual,np.clip(start,self.limits[:5,0]+1e-5,self.limits[:5,1]-1e-5),bounds=(self.limits[:5,0],self.limits[:5,1]),max_nfev=150)
        return sol.x
    def metrics(self):
        a=self.addresses[self.object_id];body=self.bodies[self.object_id]
        rotation=self.data.xmat[body].reshape(3,3);half=.5*np.abs(rotation)@np.array(self.spec["extent"])
        p=self.position();goal=np.array(TASK["basket_xy"])
        contained=bool(np.all(np.abs(p[:2]-goal)+half[:2]<np.array(TASK["basket_inner_half_xy"])+.001))
        supported=bool(.004 < p[2] < .012+half[2]+.025)
        shift={k:float(np.linalg.norm(self.position(k)-v)) for k,v in self.initial.items() if k!=self.object_id}
        joint=self.model.joint("item_"+self.object_id+"_free").id;v=int(self.model.jnt_dofadr[joint])
        speed=float(np.linalg.norm(self.data.qvel[v:v+3]))
        upaxis=1 if self.object_id=="tape" else 2
        upright=float(abs(rotation[2,upaxis]))>np.cos(np.deg2rad(15))
        pose_ok=upright if self.object_id in ["bottle","socket","tape"] else True
        return {"success":bool(contained and supported and pose_ok and speed<.03 and self.max_height-self.initial[self.object_id][2]>.05 and self.max_spare_displacement<.01 and self.data.qpos[5]>.85),"object":self.object_id,"layout":self.layout["id"],"contained_in_basket":contained,"supported_at_tray_height":supported,"pose_ok":bool(pose_ok),"speed_mps":speed,"lift_m":self.max_height-self.initial[self.object_id][2],"max_spare_displacement_m":self.max_spare_displacement,"object_xyz":p.tolist(),"gripper":float(self.data.qpos[5])}
    def expert(self,grasp_adjust=(0,0,0),close=-.15,grasp_yaw_adjust=0.):
        offset=np.array(self.spec["grasp_local"],float)+grasp_adjust
        # Circular objects do not require their arbitrary texture yaw to choose
        # a grasp. Keep their world-frame approach consistent and observable.
        symmetric=self.object_id in ["bottle","socket","tape"]
        if symmetric:
            grasp_yaw=0.
            rotation=np.eye(3)
            if self.object_id=="bottle" and self.layout["id"]=="E":
                grasp_yaw=np.deg2rad(150.)
                c,s=np.cos(grasp_yaw),np.sin(grasp_yaw)
                rotation=np.array([[c,-s,0],[s,c,0],[0,0,1]])
        else:
            c,s=np.cos(self.yaw),np.sin(self.yaw)
            rotation=np.array([[c,-s,0],[s,c,0],[0,0,1]])
            grasp_yaw=self.yaw+(np.pi/2 if self.object_id=="screwdriver" else 0.)
            if self.object_id=="screwdriver" and self.layout["id"]=="E":grasp_yaw-=np.pi
        grasp_yaw+=grasp_yaw_adjust
        grasp=self.position()+rotation@offset
        goal_yaw=grasp_yaw
        goal=np.array([*TASK["basket_xy"],.010+self.spec["extent"][2]/2])
        if self.object_id=="tape":goal[2]=.010+self.spec["extent"][1]/2
        goal+=rotation@offset
        goal[2]=max(goal[2],.075)
        rng=np.random.default_rng(self.seed+9383)
        goal[:2]+=rng.uniform(-.008,.008,2)
        lift=float(rng.uniform(.14,.16));transfer=float(rng.uniform(.16,.18))
        points=[(grasp+[0,0,.13],grasp_yaw,1.3,45),(grasp,grasp_yaw,1.3,50),(grasp,grasp_yaw,close,50),(grasp+[0,0,lift],grasp_yaw,close,55),(goal+[0,0,transfer],goal_yaw,close,90),(goal,goal_yaw,close,65),(goal,goal_yaw,1.3,45),(goal+[0,0,transfer],goal_yaw,1.3,45)]
        current=self.state()
        for phase,(point,yaw,grip,steps) in enumerate(points):
            steps=int(round(steps*rng.uniform(.92,1.08)))
            end=np.r_[self.ik(point,yaw,current),grip]
            for a in np.linspace(0,1,steps):
                smooth=a*a*(3-2*a)
                yield phase,((1-smooth)*current+smooth*end)
            current=end
        for _ in range(120):yield 8,current.copy()
    def close(self):
        for r in self.renderers.values():r.close()
