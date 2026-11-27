sunshine = 1000
class Plant:
    def __init__(self,cost,cold,hp,attack,attack_gap):
        self.cost=cost
        self.cold=cold
        self.hp=hp
        self.attack=attack
        self.attack_gap=attack_gap
    def attack_area(self):
        print("攻击范围")
    def attack_goal(self):
        print("攻击目标")
class Peashooter(Plant):
    def __init__(self):
         self.cost=100
         self.cold=5.00
         self.hp=300
         self.attack=20.00
         self.attack_gap=1.40
    def attack_area(self):
        print("单体侧行")
    def attack_goal(self):
        print("单体")
    def display_info(self):
        print(f"植物: 豌豆射手, 阳光消耗: {self.cost},冷却时间：{self.cold},生命值：{self.hp},攻击力：{self.attack},攻击间隔：{self.attack_gap},攻击范围：{self.attack_area},攻击目标：{self.attack_goal}")
    
class Coldshooter(Plant):
    def __init__(self):
         self.cost=150
         self.cold=5.00
         self.hp=300
         self.attack=20.00
         self.attack_gap=1.40
    def attack_area(self):
        print("右侧单行")
    def attack_goal(self):
        print("单体")
    def display_info(self):
        print(f"植物: 寒冰射手, 阳光消耗: {self.cost},冷却时间：{self.cold},生命值：{self.hp},攻击力：{self.attack},攻击间隔：{self.attack_gap},攻击范围：{self.attack_area},攻击目标：{self.attack_goal}")

class Sunflower(Plant):
    def __init__(self):
        self.cost=50
        self.cold=5.00
        self.hp=300
        #self.sun_output1=50(需要说明吗？)
    def sun_output(self):
        self.sun_output1=50
    def gap_made(self):
        self.gap_made1=24.30
    def display_info(self):
        print(f"植物: 向日葵, 阳光消耗: {self.cost}，冷却时间：{self.cold},生命值：{self.hp},阳光产量：{self.sun_output},产量间隔{self.gap_made}")
def sun_cost(num):
    global sunshine
    if sunshine>=num:
        sunshine-=num
        print(f"消耗阳光{num},剩余阳光{sunshine}")
        return True
    else:
        print(f"阳光不足")
        return False


        
if __name__ == "__main__":
   
    
    #调用方法，扣除对应阳光创建实例
    p1=Peashooter()
    if  sun_cost(p1.cost):
        print(f"豌豆射手种植成功")
    else:
        p1=None
    s1=Sunflower()
    if  sun_cost(s1.cost):
            print(f"向日葵种植成功")
    else:
        s1=None

    c1=Coldshooter()
    if  sun_cost(p1.cost):
            print(f"豌豆射手种植成功")
    else:
        p1=None
    p1.display_info
    s1.display_info
    c1.display_info