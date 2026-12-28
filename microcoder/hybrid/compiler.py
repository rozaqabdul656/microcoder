"""Compile only parsed, whitelisted logic plans to standalone Go."""
from .logic import parse,LIST,RED,BIN,L,I,B
def compile_go(plan,name="Solve"):
 if not name.isascii() or not name.isidentifier() or not name[0].isupper():raise ValueError("function name")
 typ,tree=parse(plan)
 def expr(t):
  op,*a=t
  if op in ("xs","k"):return op
  if op=="zero":return "int64(0)"
  if op=="one":return "int64(1)"
  if op in LIST:return f'listOp("{op}", {expr(a[0])}, k)'
  if op in RED:return f'reduce("{op}", {expr(a[0])})'
  if op in BIN:
   if op in ("greater","less","equal"):return f'({expr(a[0])} '+{"greater":">","less":"<","equal":"=="}[op]+f' {expr(a[1])})'
   return f'bin("{op}", {expr(a[0])}, {expr(a[1])})'
  if op=="choose":return "choose("+", ".join(map(expr,a))+")"
  raise ValueError(op)
 go_type={L:"[]int64",I:"int64",B:"bool"}[typ]
 return RUNTIME+f'\nfunc {name}(xs []int64, k int64) (result {go_type}, err error) {{\n defer func() {{ if p:=recover();p!=nil {{ if e,ok:=p.(logicError);ok {{ err=e }} else {{ panic(p) }} }} }}()\n if len(xs)>32 || k < -100 || k > 100 {{ panic(logicError("input bounds")) }}\n for _,x:=range xs {{ if x < -100 || x > 100 {{ panic(logicError("input bounds")) }} }}\n result = {expr(tree)}\n return\n}}\n'
RUNTIME='''package logic
import "sort"
type logicError string
func (e logicError) Error() string {return string(e)}
const limit int64=1000000000000
func check(x int64) int64 {if x < -limit || x > limit {panic(logicError("value bounds"))};return x}
func abs(x int64) int64 {if x<0{return -x};return x}
func mult(a,b int64) int64 {if b!=0 && abs(a)>limit/abs(b){panic(logicError("value bounds"))};return check(a*b)}
func listOp(op string,a []int64,k int64) []int64 {
 b:=make([]int64,0,len(a));seen:=map[int64]bool{};var total int64
 for i,x:=range a {
  switch op {
  case "positive":if x>0 {b=append(b,x)}
  case "negative":if x<0 {b=append(b,x)}
  case "even":if x%2==0 {b=append(b,x)}
  case "odd":if x%2!=0 {b=append(b,x)}
  case "above":if x>k {b=append(b,x)}
  case "below":if x<k {b=append(b,x)}
  case "atleast":if x>=k {b=append(b,x)}
  case "atmost":if x<=k {b=append(b,x)}
  case "nonzero":if x!=0 {b=append(b,x)}
  case "square":b=append(b,mult(x,x))
  case "absolute":b=append(b,abs(x))
  case "negate":b=append(b,-x)
  case "reverse":b=append(b,a[len(a)-1-i])
  case "sort":b=append(b,x)
  case "unique":if !seen[x] {seen[x]=true;b=append(b,x)}
  case "changes":if i>0 {b=append(b,check(x-a[i-1]))}
  case "prefixsum":total=check(total+x);b=append(b,total)
  case "offset":b=append(b,check(x+k))
  case "dropfirst":if i>0 {b=append(b,x)}
  case "droplast":if i+1<len(a) {b=append(b,x)}
  default:panic(logicError("invalid op"))
  }
 }
 if op=="sort" {sort.Slice(b,func(i,j int)bool{return b[i]<b[j]})}
 return b
}
func reduce(op string,a []int64) int64 {
 if op=="count" {return int64(len(a))}
 if op=="product" {p:=int64(1);for _,x:=range a {p=mult(p,x)};return p}
 if len(a)==0 {return 0}
 if op=="first" {return a[0]}
 if op=="last" {return a[len(a)-1]}
 if op=="sum" {var s int64;for _,x:=range a {s+=x};return check(s)}
 v:=a[0];for _,x:=range a[1:] {if op=="minimum"&&x<v||op=="maximum"&&x>v {v=x}}
 return v
}
func bin(op string,a,b int64) int64 {switch op {case "plus":return check(a+b);case "minus":return check(a-b);case "times":return mult(a,b);case "minof":if a<b{return a};return b;case "maxof":if a>b{return a};return b};panic(logicError("invalid op"))}
func choose(c bool,a,b int64) int64 {if c{return a};return b}
'''
