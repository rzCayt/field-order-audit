"""Strict finite evaluator for a side-effect-free subset of Python return expressions.
Unknown syntax, unsupported values, or budgets count as failure. No eval/exec/import of candidate code.
"""
import ast,math,operator,itertools
class Unsupported(Exception):pass
def val(v):
    if type(v) in (bool,type(None)):return v
    if type(v)==int and v.bit_length()<=140:return v
    if type(v)==float and math.isfinite(v) and abs(v)<1e34:return v
    if type(v) in (str,tuple,list,set,dict,range) and len(v)<=256:
        if len(str(v))<3000:return v
    raise Unsupported(type(v))
bops={ast.Add:operator.add,ast.Sub:operator.sub,ast.Mult:operator.mul,ast.Div:operator.truediv,ast.FloorDiv:operator.floordiv,ast.Mod:operator.mod,ast.Pow:operator.pow,ast.BitXor:operator.xor,ast.BitAnd:operator.and_,ast.BitOr:operator.or_}
cops={ast.Eq:operator.eq,ast.NotEq:operator.ne,ast.Lt:operator.lt,ast.LtE:operator.le,ast.Gt:operator.gt,ast.GtE:operator.ge,ast.In:lambda a,b:a in b,ast.NotIn:lambda a,b:a not in b,ast.Is:operator.is_,ast.IsNot:operator.is_not}
funcs={'min':min,'max':max,'abs':abs,'len':len,'sorted':sorted,'sum':sum,'set':set,'list':list,'tuple':tuple,'str':str,'int':int,'float':float,'all':all,'any':any,'round':round,'bin':bin,'ord':ord,'chr':chr,'bool':bool,'range':range,'reversed':lambda x:list(reversed(x)),'zip':lambda x,y:list(zip(x,y)),'enumerate':lambda x:list(enumerate(x))}
methods={'lower':str.lower,'upper':str.upper,'strip':str.strip,'split':str.split,'join':str.join,'swapcase':str.swapcase,'isdigit':str.isdigit,'isalpha':str.isalpha,'isupper':str.isupper,'islower':str.islower,'startswith':str.startswith,'endswith':str.endswith,'capitalize':str.capitalize,'title':str.title,'find':str.find}
def single_return(src):
    if len(src)>2400:raise Unsupported()
    p=ast.parse(src.strip())
    if len(p.body)!=1: raise Unsupported()
    fn=p.body[0]
    if isinstance(fn,ast.FunctionDef):
        if fn.decorator_list or fn.args.kwonlyargs or fn.args.defaults or fn.args.vararg or fn.args.kwarg:raise Unsupported()
        y=fn.body
        if isinstance(y[0],ast.Expr) and isinstance(y[0].value,ast.Constant) and isinstance(y[0].value.value,str):y=y[1:]
        if len(y)!=1 or not isinstance(y[0],ast.Return):raise Unsupported()
        return [a.arg for a in fn.args.args],y[0].value
    if isinstance(fn,(ast.Return,ast.Expr)):return None,fn.value
    raise Unsupported()
def compute(tree,env):
    budget=4000
    def go(n,e):
        nonlocal budget
        budget-=1
        if budget<0:raise Unsupported('complexity')
        return val(raw(n,e))
    def raw(n,e):
        if isinstance(n,ast.Constant):return n.value
        if isinstance(n,ast.Name):return e[n.id]
        if type(n) in [ast.List,ast.Tuple,ast.Set]:
            return {ast.List:list,ast.Tuple:tuple,ast.Set:set}[type(n)](go(x,e) for x in n.elts)
        if isinstance(n,ast.BinOp):
            a=go(n.left,e);b=go(n.right,e)
            if isinstance(n.op,ast.Pow) and (type(b)!=int or abs(b)>12):raise Unsupported()
            if isinstance(n.op,ast.Mod) and type(a) in [str,bytes]:raise Unsupported()
            if isinstance(n.op,ast.Mult):
                if isinstance(a,(str,tuple,list)) and (type(b)!=int or abs(b)>256):raise Unsupported()
                if isinstance(b,(str,tuple,list)) and (type(a)!=int or abs(a)>256):raise Unsupported()
            return bops[type(n.op)](a,b)
        if isinstance(n,ast.UnaryOp):return {ast.USub:operator.neg,ast.UAdd:operator.pos,ast.Not:operator.not_,ast.Invert:operator.invert}[type(n.op)](go(n.operand,e))
        if isinstance(n,ast.Compare):
            head=go(n.left,e)
            for op,b in zip(n.ops,n.comparators):
                nxt=go(b,e)
                if not cops[type(op)](head,nxt):return False
                head=nxt
            return True
        if isinstance(n,ast.IfExp):return go(n.body if go(n.test,e) else n.orelse,e)
        if isinstance(n,ast.BoolOp):
            for v in n.values:
                last=go(v,e)
                if bool(last)==isinstance(n.op,ast.Or):return last
            return last
        if isinstance(n,ast.Subscript):
            a=go(n.value,e)
            if isinstance(n.slice,ast.Slice):
                return a[slice(*(None if t is None else go(t,e) for t in (n.slice.lower,n.slice.upper,n.slice.step)))]
            return a[go(n.slice,e)]
        if isinstance(n,(ast.GeneratorExp,ast.SetComp,ast.ListComp)):
            if len(n.generators)!=1:raise Unsupported()
            g=n.generators[0];z=[]
            if g.is_async:raise Unsupported()
            for x in go(g.iter,e):
                kv=e.copy()
                if isinstance(g.target,ast.Name):kv[g.target.id]=val(x)
                elif isinstance(g.target,ast.Tuple):
                    if len(g.target.elts)!=len(x):raise Unsupported()
                    for k,v in zip(g.target.elts,x):kv[k.id]=val(v)
                else:raise Unsupported()
                if all(go(cond,kv) for cond in g.ifs):z.append(go(n.elt,kv))
            return set(z) if isinstance(n,ast.SetComp) else z
        if isinstance(n,ast.Call):
            if any(k.arg!='reverse' for k in n.keywords):raise Unsupported()
            kwargs={k.arg:go(k.value,e) for k in n.keywords}
            args=[go(t,e) for t in n.args]
            if isinstance(n.func,ast.Name):
                key=n.func.id
                if key in e:raise Unsupported()
                if key=='round' and len(args)>1 and abs(args[1])>100:raise Unsupported()
                if key=='int' and len(args)>1:raise Unsupported()
                return funcs[key](*args,**kwargs)
            if isinstance(n.func,ast.Attribute):
                v=go(n.func.value,e);key=n.func.attr
                if key=='count' and not kwargs and type(v) in (list,tuple,str):return v.count(*args)
                if key=='index' and not kwargs and type(v) in (list,tuple,str):return v.index(*args)
                if type(v) is str and not kwargs:return methods[key](v,*args)
        raise Unsupported(type(n).__name__)
    return go(tree,env)
def same(a,b,tol):
    if isinstance(a,float) or isinstance(b,float):
        return type(a) in [int,float] and type(b) in [int,float] and math.isclose(a,b,abs_tol=tol,rel_tol=1e-7)
    return type(a)==type(b) and a==b
def solve(src,inputs,names=None):
    ns,t=single_return(src)
    ns=ns or names
    if not ns or len(ns)!=len(inputs[0]):raise Unsupported()
    ans=[]
    for x in inputs:
        if len(x)!=len(ns):raise Unsupported()
        out=compute(t,{k:val(v) for k,v in zip(ns,x)})
        if type(out) not in (int,float,str,list,bool,tuple,set,type(None)):raise Unsupported()
        ans.append(out)
    return ans
