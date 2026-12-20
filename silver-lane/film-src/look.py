from action import *
a=pose([-.11,-.64,.63,.36,-.95,.31]); p=grip(a)
v=[View(orbit(p+[-.04,0,.003],.248,135,16,.4,focus=p,dof=76),a),
   View(orbit([.31,0,.152],.99,16,19,1.75,dof=15),T[3].arm(0)),
   View(orbit([.31,0,.235],1.26,-17,15,2.1,dof=10),T[8].arm(-.35)),
   View(orbit([.26,0,.239],1.27,12,11,1.9,dof=14),T[8].arm(.17),T[8].ball(.17)),
   View(orbit([.52,0,.00],.87,0,89.999,2.8),T[3].arm(.7),T[3].land),
   View(orbit([.585,0,.043],.41,30,20,.6,focus=C,dof=52),a,C)]
write(v,samples=12)
