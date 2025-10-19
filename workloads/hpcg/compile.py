import os
import sys

os.chdir("build/")

make_path = "setup/Make.GCC_OMP"

#Compile ComputePrologation 
print("*** Compiling ComputePrologation ***")
cmd = "sed -i \'s/HPGSym/HPGPro/g\' " + make_path
os.system(cmd)
os.system("make -j")
os.system("mv bin/xhpcg bin/xhpcg_HPGPro")
os.system("make clean")

#Compile ComputeRestriction 
print("*** Compiling ComputeRestriction ***")
cmd = "sed -i \'s/HPGPro/HPGRes/g\' " + make_path
os.system(cmd)
os.system("make -j")
os.system("mv bin/xhpcg bin/xhpcg_HPGRes")
os.system("make clean")

#Compile ComputeSPMV 
print("*** Compiling ComputeSPMV ***")
cmd = "sed -i \'s/HPGRes/HPGSpm/g\' " + make_path
os.system(cmd)
os.system("make -j")
os.system("mv bin/xhpcg bin/xhpcg_HPGSpm")
os.system("make clean")

#Compile ComputeSYMGS
print("*** Compiling ComputeSYMGS ***")
cmd = "sed -i \'s/HPGSpm/HPGSym/g\' " + make_path
os.system(cmd)
os.system("make -j")
os.system("mv bin/xhpcg bin/xhpcg_HPGSym")
os.system("make clean")

