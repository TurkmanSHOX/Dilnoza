# ============================================
# 3-AMALIYOT - TOPSHIRIQ 19
# a=5, b=10, c=15
# Amallar: [a+b, b-c, a*c]
# ============================================

import numpy as np
import time

print("="*70)
print("3-AMALIYOT - TOPSHIRIQ 19")
print("SoA (Structure of Arrays) + NumPy SIMD")
print("="*70)

# Ma'lumotlar
print("\nMA'LUMOTLAR:")
print("a = 5")
print("b = 10")
print("c = 15")
print("Amallar: [a+b, b-c, a*c]")

# Oddiy skalar qiymatlar
print("\n" + "="*70)
print("1. ODDIY SKALAR QIYMATLAR")
print("="*70)

a = 5
b = 10
c = 15

print(f"a = {a}")
print(f"b = {b}")
print(f"c = {c}")

# SoA tarzida massivga joylashtirish
print("\n" + "="*70)
print("2. SoA TUZILMASIDA MASSIV YARATISH")
print("="*70)

# Skalar qiyatlarni NumPy massivga joylash
vec = np.array([a, b, c], dtype=np.float64)

print(f"SoA massivi: {vec}")
print(f"Ma'lumotlar turi: {vec.dtype}")
print(f"Xotira: {vec.nbytes} bytes")

# Oddiy Python bilan hisoblash
print("\n" + "="*70)
print("3. ODDIY PYTHON BILAN HISOBLASH")
print("="*70)

boshlash = time.time()

natija_1_oddiy = a + b
natija_2_oddiy = b - c
natija_3_oddiy = a * c

tugash = time.time()
oddiy_vaqt = tugash - boshlash

print(f"a + b = {natija_1_oddiy}")
print(f"b - c = {natija_2_oddiy}")
print(f"a * c = {natija_3_oddiy}")
print(f"Vaqt: {oddiy_vaqt:.9f} soniya")

# NumPy SIMD bilan hisoblash
print("\n" + "="*70)
print("4. NUMPY SIMD BILAN HISOBLASH")
print("="*70)

boshlash = time.time()

# Vektorlashtirilgan amallar
natija_1_simd = vec[0] + vec[1]  # a + b
natija_2_simd = vec[1] - vec[2]  # b - c
natija_3_simd = vec[0] * vec[2]  # a * c

# Barcha natijalarni bitta massivda
natijalar = np.array([natija_1_simd, natija_2_simd, natija_3_simd])

tugash = time.time()
simd_vaqt = tugash - boshlash

print(f"a + b = {natija_1_simd}")
print(f"b - c = {natija_2_simd}")
print(f"a * c = {natija_3_simd}")
print(f"Natijalar massivi: {natijalar}")
print(f"Vaqt: {simd_vaqt:.9f} soniya")

# Natijalar jadvali
print("\n" + "="*70)
print("5. NATIJALAR JADVALI")
print("="*70)
print(f"{'Amal':<15} {'Ifoda':<15} {'Natija':<15}")
print("-"*70)
print(f"{'Qo\'shish':<15} {f'{a}+{b}':<15} {natija_1_oddiy:<15}")
print(f"{'Ayirish':<15} {f'{b}-{c}':<15} {natija_2_oddiy:<15}")
print(f"{'Ko\'paytirish':<15} {f'{a}*{c}':<15} {natija_3_oddiy:<15}")
print("-"*70)

# Katta massivda SoA afzalligi
print("\n" + "="*70)
print("6. KATTA MASSIVDA SoA + SIMD AFZALLIGI (10,000,000 ELEMENT)")
print("="*70)

N = 10_000_000

print(f"\n▶ {N:,} elementli massivlar yaratilmoqda...")
a_katta = np.random.rand(N) * 100
b_katta = np.random.rand(N) * 100
c_katta = np.random.rand(N) * 100

print(f"✓ Xotira: {(a_katta.nbytes + b_katta.nbytes + c_katta.nbytes) / 1024 / 1024:.2f} MB")

# Python sikli (AoS kabi)
print(f"\n▶ Python sikli (100,000 element)...")
boshlash = time.time()
r1, r2, r3 = [], [], []
for i in range(100000):
    r1.append(a_katta[i] + b_katta[i])
    r2.append(b_katta[i] - c_katta[i])
    r3.append(a_katta[i] * c_katta[i])
tugash = time.time()
sikl_vaqt = tugash - boshlash
print(f"✓ Vaqt: {sikl_vaqt:.6f} s")

# NumPy SIMD (SoA)
print(f"\n▶ NumPy SIMD ({N:,} element)...")
boshlash = time.time()
result1 = a_katta + b_katta
result2 = b_katta - c_katta
result3 = a_katta * c_katta
tugash = time.time()
simd_katta_vaqt = tugash - boshlash
print(f"✓ Vaqt: {simd_katta_vaqt:.6f} s")

# Taqqoslash
taxminiy = sikl_vaqt * (N / 100000)
print("\n" + "="*70)
print("TAQQOSLASH:")
print("="*70)
print(f"Python sikli (taxminiy): {taxminiy:.2f} s")
print(f"NumPy SIMD (haqiqiy):    {simd_katta_vaqt:.6f} s")
print(f"\n🚀 SoA + SIMD {taxminiy/simd_katta_vaqt:.0f}x TEZROQ!")

# VLIW tushuntirish
print("\n" + "="*70)
print("7. VLIW ARXITEKTURASI VA SoA BOG'LANISHI")
print("="*70)

print("\n📚 VLIW (Very Long Instruction Word):")
print("  Bitta buyruq bir nechta mustaqil amallarni")
print("  parallel bajaradi.")

print("\n💡 SoA + VLIW + SIMD kombinatsiyasi:")
print("  1. SoA - ma'lumotlar alohida massivlarda")
print("  2. VLIW - parallel amallar:")
print("       - a + b")
print("       - b - c")
print("       - a * c")
print("  3. SIMD - har bir amal ko'p elementni qayta ishlaydi")

print("\n⚡ Natijada:")
print("  Barcha amallar bir vaqtning o'zida va barcha")
print("  elementlar parallel qayta ishlanadi!")

print("\n" + "="*70)
print("✓ TOPSHIRIQ 19 YAKUNLANDI!")
print("="*70)