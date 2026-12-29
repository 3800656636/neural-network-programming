# Task designers use these groupings for grading. The language teacher receives the unordered candidate labels and a single word only.
import numpy as np
aliases=[
 ['向右','向左','向上','向下','慢速','快速'],
 ['右边','左边','上方','下方','低速','高速'],
 ['右侧','左侧','上边','下边','缓慢','迅速'],
 ['右','左','上','下','慢','快'],
 ['往右','左移','上移','下降','缓缓','急速'],
 ['右移','往左','上升','下移','慢慢','加速'],
 ['right','left','up','down','slow','fast'],
 ['rightward','leftward','upward','downward','slowly','rapidly'],
 ['to the right','to the left','above','below','low speed','high speed'],
 ['move right','move left','move up','move down','sluggish','swift']]
opwords=[
 ['直行','保持原方向','沿原方向继续前进'],
 ['掉头','旋转一百八十度','朝相反的方向行进'],
 ['顺时针旋转90度','向自己的右手边转直角','右转四分之一圈'],
 ['逆时针旋转90度','向自己的左手边转直角','左转四分之一圈'],
 ['把方向左右翻转','关于竖直轴做镜面反射','水平镜像翻转'],
 ['把方向上下翻转','关于水平轴做镜面反射','垂直镜像翻转']]
direct='右左上下'
speeds='慢快'
