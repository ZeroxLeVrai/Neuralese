; neuralese_kernels.ll — noyaux bit-precision du toolkit Neuralese
; soumis a Aegis-bv (ZeroxLeVrai/Aegis-bv 0.1.0) pour superoptimisation
; certifiee Lean 4 (bv_decide, fail-closed).
;
; Certificats PAR BLOC : l'equivalence du fichier entier n'est pas
; revendiquee. Chaque fonction est une spec i64 SSA mono-bloc ; Aegis-bv
; cherche un programme equivalent moins cher et ne livre rien sans preuve.

; clear_lowest : efface le bit de poids faible actif (masques de blocs
; de bits pendant le balayage XOR).
define i64 @clear_lowest(i64 %x) {
entry:
  %m1 = sub i64 %x, 1
  %r = and i64 %x, %m1
  ret i64 %r
}

; b64_char_val : valeur 6 bits d'un caractere base64, sans branchement
; (boucle interne du decodeur). Renvoie -1 si le caractere est invalide.
define i64 @b64_char_val(i64 %c) {
entry:
  %t1 = sub i64 %c, 65
  %c1 = icmp ult i64 %t1, 26
  %v1 = select i1 %c1, i64 %t1, i64 -1
  %t2 = sub i64 %c, 97
  %c2 = icmp ult i64 %t2, 26
  %a2 = add i64 %t2, 26
  %v2 = select i1 %c2, i64 %a2, i64 %v1
  %t3 = sub i64 %c, 48
  %c3 = icmp ult i64 %t3, 10
  %a3 = add i64 %t3, 52
  %v3 = select i1 %c3, i64 %a3, i64 %v2
  %c4 = icmp eq i64 %c, 43
  %v4 = select i1 %c4, i64 62, i64 %v3
  %c5 = icmp eq i64 %c, 47
  %v5 = select i1 %c5, i64 63, i64 %v4
  ret i64 %v5
}

; bitrev64 : inversion des 64 bits (remise en ordre LSB-first des flux
; de tokens compacts).
define i64 @bitrev64(i64 %x) {
entry:
  %s1 = lshr i64 %x, 1
  %m1 = and i64 %s1, 6148914691236517205
  %s2 = shl i64 %x, 1
  %m2 = and i64 %s2, -6148914691236517206
  %r1 = or i64 %m1, %m2
  %s3 = lshr i64 %r1, 2
  %m3 = and i64 %s3, 3689348814741910323
  %s4 = shl i64 %r1, 2
  %m4 = and i64 %s4, -3689348814741910324
  %r2 = or i64 %m3, %m4
  %s5 = lshr i64 %r2, 4
  %m5 = and i64 %s5, 1085102592571150095
  %s6 = shl i64 %r2, 4
  %m6 = and i64 %s6, -1085102592571150096
  %r3 = or i64 %m5, %m6
  %s7 = lshr i64 %r3, 8
  %m7 = and i64 %s7, 71777214294589695
  %s8 = shl i64 %r3, 8
  %m8 = and i64 %s8, -71777214294589696
  %r4 = or i64 %m7, %m8
  %s9 = lshr i64 %r4, 16
  %m9 = and i64 %s9, 281470681808895
  %s10 = shl i64 %r4, 16
  %m10 = and i64 %s10, -281470681808896
  %r5 = or i64 %m9, %m10
  %s11 = lshr i64 %r5, 32
  %s12 = shl i64 %r5, 32
  %r6 = or i64 %s11, %s12
  ret i64 %r6
}

; bitrev8 : inversion des 8 bits d'un octet (tokens compacts LSB-first
; dans les mini-formats Neuralese).
define i64 @bitrev8(i64 %x) {
entry:
  %s1 = lshr i64 %x, 1
  %m1 = and i64 %s1, 85
  %s2 = shl i64 %x, 1
  %m2 = and i64 %s2, 170
  %r1 = or i64 %m1, %m2
  %s3 = lshr i64 %r1, 2
  %m3 = and i64 %s3, 51
  %s4 = shl i64 %r1, 2
  %m4 = and i64 %s4, 204
  %r2 = or i64 %m3, %m4
  %s5 = lshr i64 %r2, 4
  %s6 = shl i64 %r2, 4
  %r3 = or i64 %s5, %s6
  ret i64 %r3
}

; gray_encode : encodage de Gray (transitions de bits, packing compact
; des index de tokens dans les flux Neuralese).
define i64 @gray_encode(i64 %x) {
entry:
  %s = lshr i64 %x, 1
  %r = xor i64 %x, %s
  ret i64 %r
}

; popcount64 : nombre de bits actifs (score de densite d'information des
; mots extraits des dumps).
define i64 @popcount64(i64 %x) {
entry:
  %s1 = lshr i64 %x, 1
  %m1 = and i64 %s1, 6148914691236517205
  %a1 = sub i64 %x, %m1
  %s2 = lshr i64 %a1, 2
  %m2 = and i64 %s2, 3689348814741910323
  %m3 = and i64 %a1, 3689348814741910323
  %a2 = add i64 %m3, %m2
  %s3 = lshr i64 %a2, 4
  %a3 = add i64 %a2, %s3
  %m4 = and i64 %a3, 1085102592571150095
  %k1 = mul i64 %m4, 72340172838076673
  %s4 = lshr i64 %k1, 56
  ret i64 %s4
}
