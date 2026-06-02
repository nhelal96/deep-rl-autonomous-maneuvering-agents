import sys
import gym
from gym import spaces
import numpy as np
import random
import time
import math
from colorama import Fore

#linux
try:
    sys.path.append("carla-0.9.5-py3.5-linux-x86_64.egg")
except IndexError:
    print(Fore.YELLOW+'CarlaEnv log: cant append carla #egg'+Fore.WHITE)

#
## windows
#try:
#    sys.path.append("carla-0.9.5-py3.7-win-amd64.egg")
#except IndexError:
#    print(Fore.YELLOW+'CarlaEnv log: cant append carla egg'+Fore.WHITE)


import carla
from carla import ColorConverter as cc
import cv2 as cv

'''
ValueError: Cannot feed value of shape (1, 195, 720) for 
Tensor 'input/input/Ob:0', which has shape '(?, 200, 350, 1)'
'''


class CarlaEnv(gym.Env):
    # initial variables
    callibaration_shape=(195,720)
    callibarationRGB_shape=(195,720,1)
    
    num_envs=1
    n_actions=1
    actors=[]
    collision_data=invasion_data=0
    off_road=None
    wait=300
    rgb_data=None
    seg_data=None
    episode_limit=50
    
    
    reset_timer=0
    timer=0
    done=False
    off_road=False
    prev_steer=0
    SHOW_VIEW=True
    view=None
    

    metadata = {'render.modes': ['human']}
    
    def __init__(self,env_id,host='127.0.0.1', port=2000,timeout=10):
        super(CarlaEnv,self).__init__()
    
        self.env_id=env_id
        self.host=host
        self.port=port
        self.timeout=timeout
        
        self.observation_space=spaces.Box(0, 255, self.callibarationRGB_shape)
        self.action_space = spaces.Box(-1, 1, shape=(self.n_actions,))
        # self.action_space = spaces.Discrete(3)
        
        self.blueprint=self._connect()
        self.vehicle=self._add_vehicle(self.blueprint)
        self._add_actors()
        

    
    def _connect(self):
        self.client = carla.Client(self.host,self.port)
        self.client.set_timeout(self.timeout)
        self.world = self.client.get_world()
        self.map=self.world.get_map()
        print(Fore.YELLOW+'CarlaEnv log: env no. {0} client connected'.format(self.env_id)+Fore.WHITE)
        return self.world.get_blueprint_library()
    
    def _add_vehicle(self,blueprint):
        car = blueprint.filter('isetta')[0]
        self.spawn_points=self.map.get_spawn_points()
        self.crucial_points=self.get_crucial_points()
        transform = random.choice(self.spawn_points)
        vehicle = self.world.spawn_actor(car, transform)        
        self.actors.append(vehicle)
        return vehicle


    
    def get_crucial_points(self):
        # (lane_di,waypoint number)
        ps=[(1,3),(6,1),(7,1),(8,0),(9,0),(9,1),(10,2),(16,0),(18,0)]
        cp=[]
        
        for p in ps:
            w=[]
            for point in self.spawn_points:
                loc=point.location
                pt=self.map.get_waypoint(loc)
                if pt.road_id==p[0]:
                    w.append(pt)

            cp.append(w[p[1]])
    
        return cp
    


    def _add_actors(self):
        transform = carla.Transform(carla.Location(x=0.30, y=0, z=1.30),
                                    carla.Rotation(pitch=0, yaw=0, roll=0))
        # rgb cam
        # rgb = self.blueprint.find('sensor.camera.rgb')
        # rgb.set_attribute('image_size_x', '896')
        # rgb.set_attribute('image_size_y', '512')
        # rgb.set_attribute('fov', '110')
        # rgb = self.world.spawn_actor(rgb, transform, attach_to=self.vehicle)
        # rgb.listen(lambda data: self._prepare_raw_image(data))
        # self.actors.append(rgb)
        
        # segmentation cam
        seg = self.blueprint.find('sensor.camera.semantic_segmentation')
        seg.set_attribute('image_size_x', '896')
        seg.set_attribute('image_size_y', '512')
        seg.set_attribute('fov', '110')
        seg = self.world.spawn_actor(seg, transform, attach_to=self.vehicle)
        seg.listen(lambda data: self._process_seg(data))
        self.actors.append(seg)
        
        # collision
        col= self.blueprint.find('sensor.other.collision')
        col = self.world.spawn_actor(col, transform, attach_to=self.vehicle)
        col.listen(lambda data,: self._detect_col(data))
        self.actors.append(col)
        
        # lane invasion
        inv= self.blueprint.find('sensor.other.lane_invasion')
        inv = self.world.spawn_actor(inv, transform, attach_to=self.vehicle)
        inv.listen(lambda data,: self._detect_lane_invasion(data))
        self.actors.append(inv)
    
   
    def _to_gray(self,img):
        img= img[:,:,0]*0.299+img[:,:,1]*0.587+img[:,:,2]*0.114
        img=np.expand_dims(img, -1)
        # print(img.shape)
        return img
    
    # def _prepare_raw_image(self,image,to_gray=True):
    #     img=np.array(image.raw_data,dtype=np.uint8)
    #     img=img.reshape((512,896,4))[:,:,:3]
    #     img=img[260:455:,80:800]
    #     self.view=img.copy()
    #     self.rgb_data=img.copy()
        
    def _prepare_seg(self,img):
        res=np.zeros(img.shape)
        
        mask1=img==[157, 234, 50]
        mask2=img==[128, 64, 128]
        mask=np.logical_or(mask1,mask2)
        res[mask]=1
        res[np.logical_not(mask)]=0
        r=res>0
        r2=res<255
        res[np.logical_and(r,r2)]=255
        return res  
#    
    def _process_seg(self, image):
        image.convert(cc.CityScapesPalette)
        i3=np.array(image.raw_data)
        i3=i3.reshape((512,896,4))[:,:,:3]
        i3=i3[260:455:,80:800]
        i3=self._prepare_seg(i3)
        # self.view=i3.copy()
        # 182,192
        i3=cv.resize(i3,(self.callibaration_shape[1],
                        self.callibaration_shape[0]),
                    cv.INTER_AREA)
        i3=self._to_gray(i3)
        # print(i3.shape)
        self.seg_data=i3.copy()
        self.view=i3.copy()

        
    def _detect_col(self,data):
        self.collision_data+=1
        
    
    def _detect_lane_invasion(self,data):
        self.invasion_data+=1
        
    
    def _clear_history(self):
        self.collision_data=0
        self.invasion_data=0
        
        self.reset_timer+=1
        self.timer=0
        self.done=False
        self.off_road=False
        self.prev_steer=0


    
    def _initialize_position(self):
        self.vehicle.apply_control(carla.VehicleControl(brake=0.0, throttle=0.0))
        
        if random.randint(0,9)<0:        
            transform = random.choice(self.map.get_spawn_points())
        else:
            transform =random.choice(self.crucial_points).transform
        
        self.vehicle.set_transform(transform)
        time.sleep(2)
        self.start_loc=self.vehicle.get_location()
        

    
    def _offroad(self):
        transform=self.vehicle.get_transform()
        loc=transform.location
        ret=self.map.get_waypoint(loc, project_to_road=False)
        if ret is None:
            self.off_road=True
    
    def _get_data(self):
        self.timer+=1
        self._offroad()
        return self.seg_data

    def vector(self,location_1, location_2):
        """
        Returns the unit vector from location_1 to location_2
        location_1, location_2:   carla.Location objects
        """
        x = location_2.x - location_1.x
        y = location_2.y - location_1.y
        z = location_2.z - location_1.z
        norm = np.linalg.norm([x, y, z]) + np.finfo(float).eps
    
        # return [x / norm, y / norm, z / norm]
        return norm


    def get_dist(self):
        c_loc=self.vehicle.get_location()
        dist=self.vector(c_loc,self.start_loc)
        return dist
        
    def _compute_reward(self):
        if self.invasion_data>0 or self.collision_data>0 or self.off_road==True:
            self.done=True
            return -10000
        dist=self.get_dist()
        return dist


    def _is_done(self):
        return self.done

    
    def _time_out(self):
        if time.time()>=self.episode_limit+self.timer:
            print(Fore.YELLOW+'CarlaEnv log: env no. {0} exeeded episode limit'.format(self.env_id)+Fore.WHITE)
            return True
        return False
    
    
    # ---------------------------------      
    
    
    def reset(self):
        print(Fore.YELLOW+'CarlaEnv log: env no. {0} reset for the {1} time'.format(self.env_id,
                      self.reset_timer)+Fore.WHITE)
        self._clear_history()
        self._initialize_position()
        data=self._get_data()     
        
        return data
    
    def prepare_steer(self,s):
        ts=np.clip(s,-1,1).astype(np.float32)
        ts=ts.item()
        if abs(ts-self.prev_steer)>0.25:
            if ts>0:
                steer=self.prev_steer+0.25
                if steer>1:
                    steer=1
            else:
                steer=self.prev_steer-0.25
                if steer<-1:
                    steer=-1
        else:
            steer=ts
            
        self.prev_steer=steer
        return steer
    
    def prepare_discrete_steer(self,action):
        steer=0
        if action==0:
            steer=0
        elif action==1:
            steer=0.25
        elif action==2:
            steer=-0.25
        return steer


    def draw_waypoints(self, waypoints, z=0.5):
        for w in waypoints:
            t = w.transform
            begin = t.location + carla.Location(z=z)
            angle = math.radians(t.rotation.yaw)
            end = begin + carla.Location(x=math.cos(angle), y=math.sin(angle))
            self.world.debug.draw_arrow(begin, end, arrow_size=0.5, life_time=0.1)

    
    def step(self,actions,dead=False):
                
        steer=self.prepare_steer(actions[0])
        throttle=0.3
        if not dead:
            control=carla.VehicleControl(throttle,steer,0)
        else:
            control=carla.VehicleControl(0,0,0)
        self.vehicle.apply_control(control)
        
        data=self._get_data()
        reward=self._compute_reward()
        done=self._is_done()
        return data,reward,done,{}
    
    
    def dead_command(self):
        self.step([0.,0.,0.],True)
    
    
    def close(self):
        for actor in self.actors:
            actor.destroy()

    def render(self):
        cv.imshow('front view',self.view)
        cv.waitKey(1)
