TIP_IDS=[4,8,12,16,20]
PIP_IDS=[3,6,10,14,18]

class GestureMapper:
    def fingers_up(self, landmarks):
        if not landmarks:
            return [0]*5
        fingers=[0]*5
        if landmarks[TIP_IDS[0]][0] > landmarks[PIP_IDS[0]][0]:
            fingers[0]=1
        for i in range(1,5):
            fingers[i]=1 if landmarks[TIP_IDS[i]][1] < landmarks[PIP_IDS[i]][1] else 0
        return fingers

    def map_gesture(self, fingers):
        if fingers[1]==1 and fingers[2]==1 and fingers[3]==1 and fingers[4]==1:
            return 'UP'
        if fingers in ([0,1,0,0,0],[1,1,0,0,0]):
            return 'LEFT'
        if fingers in ([0,0,0,0,1],[1,0,0,0,1]):
            return 'RIGHT'
        if fingers[1]==1 and fingers[2]==1 and fingers[3]==0 and fingers[4]==0:
            return 'DOWN'
        return None
