import cv2
import numpy as np


#灯条类
class LightBar:
    def __init__(self, contour):
        rect = cv2.minAreaRect(contour)
        (cx, cy), (w, h), angle = rect

        self.center = (cx, cy)
        self.size = (w, h)
        self.angle = angle
        self.rect = ((cx, cy), (w, h), angle)   # 供画框用

        self.width = w
        self.height = h
        if self.width < self.height:
            self.width, self.height = self.height, self.width
            self.angle += 90

        self.aspect_ratio = self.width / (self.height + 1e-6)

        _, _, bw, bh = cv2.boundingRect(contour)#（省略x,y)
        self.area = cv2.contourArea(contour)
        self.fill_ratio = self.area / (bw * bh + 1e-6)
        self.color = None #不区分颜色


# 装甲板类
class Armor:
    def __init__(self, bar1, bar2, score=0.0):
        self.bar1 = bar1
        self.bar2 = bar2
        self.score = score
        self.color = bar1.color

        self.center = ((bar1.center[0] + bar2.center[0]) / 2.0,
                       (bar1.center[1] + bar2.center[1]) / 2.0,)

        pts1 = cv2.boxPoints(bar1.rect)
        pts2 = cv2.boxPoints(bar2.rect)
        all_pts = np.vstack([pts1, pts2])
        rect = cv2.minAreaRect(all_pts)
        self.rect = rect
        self.box_points = np.int32(cv2.boxPoints(rect))

    @property
    def size(self):
        return self.rect[1]


# 所有阈值 = 类属性，所有步骤 = 方法

class ArmorDetector:
    WINDOW_NAME = 'RM Armor Debug'

    def __init__(self,
                 MIN_LIGHT_AREA=20,
                 MAX_LIGHT_AREA=500,
                 MIN_ASPECT_RATIO=1.4,
                 MAX_ASPECT_RATIO=12.0,
                 MIN_RECT_HEIGHT=3,
                 MAX_RECT_SHORT_SIDE=15,
                 MIN_FILL_RATIO=0.40,
                 MIN_COLOR_PIXELS=3,
                 MAX_TILT=25,
                 MAX_BAR_DISTANCE=100,
                 MAX_HEIGHT_DIFF=15,
                 MAX_ANGLE_DIFF=15,
                 MIN_BAR_H_RATIO=1.2,
                 MAX_BAR_H_RATIO=4.0,
                 SCORE_MIN=0.65,
                 MIN_ARMOR_SIZE=12,
                 MAX_ARMOR_SIZE=140):
        #  灯条筛选 
        self.MIN_LIGHT_AREA = MIN_LIGHT_AREA
        self.MAX_LIGHT_AREA = MAX_LIGHT_AREA
        self.MIN_ASPECT_RATIO = MIN_ASPECT_RATIO
        self.MAX_ASPECT_RATIO = MAX_ASPECT_RATIO
        self.MIN_RECT_HEIGHT = MIN_RECT_HEIGHT
        self.MAX_RECT_SHORT_SIDE = MAX_RECT_SHORT_SIDE
        self.MIN_FILL_RATIO = MIN_FILL_RATIO
        self.MIN_COLOR_PIXELS = MIN_COLOR_PIXELS
        self.MAX_TILT = MAX_TILT

        # 装甲配对 
        self.MAX_BAR_DISTANCE = MAX_BAR_DISTANCE
        self.MAX_HEIGHT_DIFF = MAX_HEIGHT_DIFF
        self.MAX_ANGLE_DIFF = MAX_ANGLE_DIFF
        self.MIN_BAR_H_RATIO = MIN_BAR_H_RATIO
        self.MAX_BAR_H_RATIO = MAX_BAR_H_RATIO
        self.SCORE_MIN = SCORE_MIN
        self.MIN_ARMOR_SIZE = MIN_ARMOR_SIZE
        self.MAX_ARMOR_SIZE = MAX_ARMOR_SIZE
       #预处理
        self.SMALL_CONTOUR_MAX_AREA = 1500
        self.CLOSE_KERNEL_SIZE = (1, 1)
        self.OPEN_KERNEL_SIZE = (2, 2)
        self.BRIGHT_V_THRESH = 200
        self.RED_EXTRA_MIN_AREA = 5
        self.RED_EXTRA_MAX_AREA = 500
        self.B_R_DIFF_THRESH = 45

        self.RED_HSV_LO1 = (0, 70, 80)
        self.RED_HSV_HI1 = (12, 255, 255)
        self.RED_HSV_LO2 = (168, 70, 80)
        self.RED_HSV_HI2 = (179, 255, 255)
        self.BLUE_HSV_LO = (82, 70, 80)
        self.BLUE_HSV_HI = (140, 255, 255)

        
        self.kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, self.CLOSE_KERNEL_SIZE)
        self.kernel_open = cv2.getStructuringElement(cv2.MORPH_RECT, self.OPEN_KERNEL_SIZE)

    # 显示
    def show_step(self, title, image):
        view = image.copy()
        if len(view.shape) == 2:
            view = cv2.cvtColor(view, cv2.COLOR_GRAY2BGR)
        cv2.putText(view, title, (10, 25), cv2.FONT_HERSHEY_SIMPLEX,
                    0.65, (0, 255, 255), 2)
        cv2.imshow(self.WINDOW_NAME, view)
        cv2.waitKey(0)


    #预处理
    def preprocess(self, img):
        B, G, R = cv2.split(img)
        b_minus_r = cv2.subtract(B, R)
        r_minus_b = cv2.subtract(R, B)

        hsv_img = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

        red_mask1 = cv2.inRange(hsv_img, np.array(self.RED_HSV_LO1), np.array(self.RED_HSV_HI1))
        red_mask2 = cv2.inRange(hsv_img, np.array(self.RED_HSV_LO2), np.array(self.RED_HSV_HI2))
        red_mask = cv2.bitwise_or(red_mask1, red_mask2)

        blue_hsv_mask = cv2.inRange(hsv_img, np.array(self.BLUE_HSV_LO), np.array(self.BLUE_HSV_HI))
        _, blue_diff_mask = cv2.threshold(b_minus_r, self.B_R_DIFF_THRESH, 255, cv2.THRESH_BINARY)
        blue_mask = cv2.bitwise_or(blue_hsv_mask, blue_diff_mask)

        _, bright_binary = cv2.threshold(hsv_img[:, :, 2], self.BRIGHT_V_THRESH, 255, cv2.THRESH_BINARY)

        red_extra = np.zeros_like(bright_binary)
        red_contours, _ = cv2.findContours(red_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in red_contours:
            area = cv2.contourArea(cnt)
            if self.RED_EXTRA_MIN_AREA <= area <= self.RED_EXTRA_MAX_AREA:
                cv2.drawContours(red_extra, [cnt], -1, 255, cv2.FILLED)

        binary = cv2.bitwise_or(bright_binary, red_extra)
        self.show_step('b', binary)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, self.kernel_close)
        self.show_step('kai', binary)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, self.kernel_open)
        self.show_step('bi', binary)

        return binary, red_mask, blue_mask, hsv_img

    #算长边到竖直方向的偏角
    def tilt_deg(self, cnt):
        box = cv2.boxPoints(cv2.minAreaRect(cnt))
        maxlen, bdx, bdy = -1, 0, 0
        for i in range(4):
            p1, p2 = box[i], box[(i + 1) % 4]
            dx, dy = abs(p2[0] - p1[0]), abs(p2[1] - p1[1])
            l2 = dx * dx + dy * dy
            if l2 > maxlen:
                maxlen, bdx, bdy = l2, dx, dy
        return np.degrees(np.arctan2(bdx, bdy + 1e-6))

    # 找灯条
    def step2_find_light_bars(self, binary, red_mask, blue_mask, draw_on):
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        light_bars = []
        filled = np.zeros_like(binary)
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < self.SMALL_CONTOUR_MAX_AREA:
                cv2.drawContours(filled, [cnt], -1, 255, cv2.FILLED)#填充小轮廓
        binary = filled
        self.show_step('填充后', binary)

        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for cnt in contours:
            area = cv2.contourArea(cnt)
            bar = LightBar(cnt)

            if area < self.MIN_LIGHT_AREA or area > self.MAX_LIGHT_AREA:
                continue

            x, y, w, h = cv2.boundingRect(cnt)
            ar = max(w, h) / (min(w, h) + 1e-6)

            x, y, bw, bh = cv2.boundingRect(cnt)
            rect_h = min(bw, bh)
            if rect_h < self.MIN_RECT_HEIGHT or rect_h > self.MAX_RECT_SHORT_SIDE:
                continue

            if ar < self.MIN_ASPECT_RATIO or ar > self.MAX_ASPECT_RATIO:
                continue

            if bar.fill_ratio < self.MIN_FILL_RATIO:
                continue

            bar_tilt = self.tilt_deg(cnt)
            if bar_tilt > self.MAX_TILT:
                continue

            contour_mask = np.zeros_like(binary)
            cv2.drawContours(contour_mask, [cnt], -1, 255, cv2.FILLED)
            red_count = cv2.countNonZero(cv2.bitwise_and(red_mask, contour_mask))#红色像素个数
            blue_count = cv2.countNonZero(cv2.bitwise_and(blue_mask, contour_mask))

            if red_count + blue_count < self.MIN_COLOR_PIXELS:
                nearby_mask = cv2.dilate(contour_mask, np.ones((5, 5), np.uint8))
                red_count = cv2.countNonZero(cv2.bitwise_and(red_mask, nearby_mask))
                blue_count = cv2.countNonZero(cv2.bitwise_and(blue_mask, nearby_mask))

            if max(red_count, blue_count) < self.MIN_COLOR_PIXELS:
                continue
            #颜色判断
            bar.color = 'red' if red_count > blue_count else 'blue'
            bar.angle = float(bar_tilt)
            light_bars.append(bar)

            box = cv2.boxPoints(bar.rect)
            box = np.intp(box)
            cv2.drawContours(draw_on, [box], 0, (0, 255, 0), 2)
            cx, cy = int(bar.center[0]), int(bar.center[1])
            cv2.circle(draw_on, (cx, cy), 4, (0, 255, 255), -1)
            cv2.putText(draw_on, str(len(light_bars) - 1),
                        (cx + 5, cy - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)

        self.show_step("Step2 - Light Bars (灯条定位)", draw_on)
        print(f"找到 {len(light_bars)} 条灯条候选")
        return light_bars

    # 角度归一化
    def norm_ang(self,a):
        return ((a % 180) + 180) % 180

    # 中间有数字的备选
    def has_center_digit(self, bar1, bar2, hsv_for_center):
        if bar1.center[0] > bar2.center[0]:
            bar1, bar2 = bar2, bar1

        cx1, cy1 = bar1.center
        cx2, cy2 = bar2.center
        avg_h = (bar1.width + bar2.width) / 2.0#（平均长度）
        mid_y = (cy1 + cy2) / 2.0

        x1 = max(0, int(cx1 + bar1.height * 0.5))
        x2 = min(hsv_for_center.shape[1], int(cx2 - bar2.height * 0.5))
        y1 = max(0, int(mid_y - avg_h * 0.55))
        y2 = min(hsv_for_center.shape[0], int(mid_y + avg_h * 0.55))

        if x2 <= x1 or y2 <= y1:
            return False

        roi = hsv_for_center[y1:y2, x1:x2]
        digit_mask = ((roi[:, :, 2] > 150) & (roi[:, :, 1] < 150)).astype(np.uint8) * 255

        count, labels, stats, centers = cv2.connectedComponentsWithStats(digit_mask, 8)
        for stat in stats[1:]:
            x, y, w, h, area = stat
            ratio = w / (h + 1e-6)
            if area >= 30 and 0.25 <= ratio <= 1.45:
                return True
        return False

    # 匹配装甲板
    def step3_match_armors(self, light_bars, draw_on):
        armors = []
        n = len(light_bars)
        candidates = []
        hsv_for_center = cv2.cvtColor(draw_on, cv2.COLOR_BGR2HSV)

        for i in range(n):
            for j in range(i + 1, n):
                b1, b2 = light_bars[i], light_bars[j]

                if b1.color != b2.color:
                    continue

                cx1, cy1 = b1.center
                cx2, cy2 = b2.center
                dx = abs(cx1 - cx2)
                dy = abs(cy1 - cy2)
                dist = np.hypot(dx, dy)

                if dist > self.MAX_BAR_DISTANCE:
                    continue
                if dx < dy * 0.8:
                    continue
                if dy > self.MAX_HEIGHT_DIFF:
                    continue

                a1, a2 = self.norm_ang(b1.angle), self.norm_ang(b2.angle)
                angle_diff = min(abs(a1 - a2), 180 - abs(a1 - a2))
                if angle_diff > self.MAX_ANGLE_DIFF:
                    continue

                avg_h = (b1.width + b2.width) / 2.0
                if avg_h < 1:
                    continue
                ratio = dx / avg_h
                if ratio < self.MIN_BAR_H_RATIO or ratio > self.MAX_BAR_H_RATIO:
                    continue

                if not self.has_center_digit(b1, b2, hsv_for_center):
                    continue
                    #两根灯条长度像不像
                length_sim = 1.0 - abs(b1.width - b2.width) / max(b1.width, b2.width, 1)
                #理想比例
                ideal = max(0.0, 1.0 - abs(ratio - 2.0) / 3.0)
                #两根灯条高度是否对齐
                flatness = max(0.0, 1.0 - dy / self.MAX_HEIGHT_DIFF)
                score = length_sim * 0.3 + ideal * 0.4 + flatness * 0.3
                armor = Armor(b1, b2, score)#新增
                armor = Armor(b1, b2)
                #两灯条 8 个顶点合并后的最小外接矩形的 (w, h)
                aw, ah = armor.size
                if min(aw, ah) < self.MIN_ARMOR_SIZE or max(aw, ah) > self.MAX_ARMOR_SIZE:
                    continue
                if score < self.SCORE_MIN:
                    continue

                candidates.append((score, i, j, armor))

        #NMS（非极大值抑制）去重
        candidates.sort(key=lambda x: x[0], reverse=True)
        used = [False] * n
        for score, i, j, armor in candidates:
            if used[i] or used[j]:
                continue
            used[i] = used[j] = True
            armors.append(armor)
            p1 = (int(light_bars[i].center[0]), int(light_bars[i].center[1]))
            p2 = (int(light_bars[j].center[0]), int(light_bars[j].center[1]))
            cv2.line(draw_on, p1, p2, (255, 0, 255), 2)
            mid = ((p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2 - 10)
            cv2.putText(draw_on, f"{score:.2f}", mid,
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 255), 1)

        self.show_step('Step3 - Armor Matching (灯条匹配)', draw_on)
        print(f"  配对出 {len(armors)} 块装甲板")
        return armors

    # 绘画
    def step4_draw_final(self, img, armors):
        result = img.copy()
        for idx, armor in enumerate(armors):
            cv2.drawContours(result, [armor.box_points], 0, (0, 0, 255), 3)
            cx, cy = int(armor.center[0]), int(armor.center[1])
            cv2.circle(result, (cx, cy), 6, (255, 0, 0), -1)
            text = f"({cx},{cy})"
            cv2.putText(result, text, (cx + 12, cy - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            print(f"  装甲板 #{idx + 1}: 中心 ({cx}, {cy})")

        self.show_step("Step4 - Final Result (最终结果)", result)
        return result
    #新增入口（流程编排）
    def detect(self, img, single=False):
        # 1. 预处理
        binary, red_mask, blue_mask, hsv = self.preprocess(img)

        # 2. 找灯条
        light_bars = self.step2_find_light_bars(
            binary, red_mask, blue_mask, draw_on=img.copy()
        )
        if not light_bars:
            print("没有找到符合条件的灯条！")
            return []

        # 3. 匹配装甲板
        armors = self.step3_match_armors(light_bars, draw_on=img.copy())

        # 4. single=True 时只保留分数最高的一个
        if single and armors:
            armors = [max(armors, key=lambda a: a.score)]
        return armors

# 入口：原来的 if __name__ 流程，改成 main
def main():
    detector = ArmorDetector()

    img = cv2.imread('/mnt/hgfs/VMShare/img(result).png')
    if img is None:
        print("图片读取失败，请检查路径！")
        return
    img = cv2.resize(img, (640, 480))
    detector.show_step('photo', img)

    # 面向对象调用完成"预处理 → 找灯条 → 匹配"
    armors = detector.detect(img, single=False)

    # 绘制最终结果
    if armors:
        detector.step4_draw_final(img, armors)
    else:
        print("没有匹配出装甲板，展示原图。")
        detector.show_step("Final Result (No Armor)", img)


if __name__ == '__main__':
    main()