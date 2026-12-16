"""
Clean, rock-solid Scratch 3.0 (.sb3) programmatic compiler.
Generates 100% vanilla Scratch 3.0 compliant project.json + hashed assets.
"""
import hashlib
import json
import math
import os
import zipfile
from typing import Any, Dict, List, Optional, Tuple, Union


class Expr:
    """Represents a Scratch reporter expression (block or literal)."""
    def __init__(self, kind: str, data: Any):
        self.kind = kind  # 'lit', 'var', 'arg', 'block'
        self.data = data

    def __add__(self, other): return op_bin("operator_add", self, other)
    def __radd__(self, other): return op_bin("operator_add", other, self)
    def __sub__(self, other): return op_bin("operator_subtract", self, other)
    def __rsub__(self, other): return op_bin("operator_subtract", other, self)
    def __mul__(self, other): return op_bin("operator_multiply", self, other)
    def __rmul__(self, other): return op_bin("operator_multiply", other, self)
    def __truediv__(self, other): return op_bin("operator_divide", self, other)
    def __rtruediv__(self, other): return op_bin("operator_divide", other, self)
    def __mod__(self, other): return op_bin("operator_mod", self, other)
    def __rmod__(self, other): return op_bin("operator_mod", other, self)
    def __neg__(self): return op_bin("operator_subtract", 0, self)

    def lt(self, other): return op_cmp("operator_lt", self, other)
    def gt(self, other): return op_cmp("operator_gt", self, other)
    def eq(self, other): return op_cmp("operator_equals", self, other)
    def le(self, other): return op_not(op_cmp("operator_gt", self, other))
    def ge(self, other): return op_not(op_cmp("operator_lt", self, other))
    def ne(self, other): return op_not(op_cmp("operator_equals", self, other))


def lit(val: Any) -> Expr:
    return Expr("lit", val)


def ensure_expr(v: Any) -> Expr:
    if isinstance(v, Expr):
        return v
    return lit(v)


def op_bin(opcode: str, a: Any, b: Any) -> Expr:
    return Expr("block", (opcode, {"NUM1": ensure_expr(a), "NUM2": ensure_expr(b)}, {}))


def op_cmp(opcode: str, a: Any, b: Any) -> Expr:
    return Expr("block", (opcode, {"OPERAND1": ensure_expr(a), "OPERAND2": ensure_expr(b)}, {}))


def op_and(a: Any, b: Any) -> Expr:
    return Expr("block", ("operator_and", {"OPERAND1": ensure_expr(a), "OPERAND2": ensure_expr(b)}, {}))


def op_or(a: Any, b: Any) -> Expr:
    return Expr("block", ("operator_or", {"OPERAND1": ensure_expr(a), "OPERAND2": ensure_expr(b)}, {}))


def op_not(a: Any) -> Expr:
    return Expr("block", ("operator_not", {"OPERAND": ensure_expr(a)}, {}))


def op_join(a: Any, b: Any) -> Expr:
    return Expr("block", ("operator_join", {"STRING1": ensure_expr(a), "STRING2": ensure_expr(b)}, {}))


def op_letter_of(idx: Any, s: Any) -> Expr:
    return Expr("block", ("operator_letter_of", {"LETTER": ensure_expr(idx), "STRING": ensure_expr(s)}, {}))


def op_length(s: Any) -> Expr:
    return Expr("block", ("operator_length", {"STRING": ensure_expr(s)}, {}))


def op_round(x: Any) -> Expr:
    return Expr("block", ("operator_round", {"NUM": ensure_expr(x)}, {}))


def op_random(a: Any, b: Any) -> Expr:
    return Expr("block", ("operator_random", {"FROM": ensure_expr(a), "TO": ensure_expr(b)}, {}))


def op_mathop(op: str, x: Any) -> Expr:
    return Expr("block", ("operator_mathop", {"NUM": ensure_expr(x)}, {"OPERATOR": [op, None]}))


def abs_(x: Any) -> Expr: return op_mathop("abs", x)
def floor_(x: Any) -> Expr: return op_mathop("floor", x)
def ceil_(x: Any) -> Expr: return op_mathop("ceiling", x)
def sqrt_(x: Any) -> Expr: return op_mathop("sqrt", x)
def sin_(x: Any) -> Expr: return op_mathop("sin", x)
def cos_(x: Any) -> Expr: return op_mathop("cos", x)
def tan_(x: Any) -> Expr: return op_mathop("tan", x)
def atan_(x: Any) -> Expr: return op_mathop("atan", x)
def asin_(x: Any) -> Expr: return op_mathop("asin", x)
def acos_(x: Any) -> Expr: return op_mathop("acos", x)


def key_pressed(key: str) -> Expr:
    return Expr("key_pressed", key)


def mouse_down() -> Expr:
    return Expr("block", ("sensing_mousedown", {}, {}))


def mouse_x() -> Expr:
    return Expr("block", ("sensing_mousex", {}, {}))


def mouse_y() -> Expr:
    return Expr("block", ("sensing_mousey", {}, {}))


def timer_() -> Expr:
    return Expr("block", ("sensing_timer", {}, {}))


def days_since_2000() -> Expr:
    return Expr("block", ("sensing_dayssince2000", {}, {}))


class TargetBuilder:
    """Builds a single Scratch 3.0 target (Stage or Sprite)."""

    def __init__(self, project: "ProjectBuilder", name: str, is_stage: bool = False):
        self.project = project
        self.name = name
        self.is_stage = is_stage
        self.variables: Dict[str, List[Any]] = {}
        self.var_ids: Dict[str, str] = {}
        self.lists: Dict[str, List[Any]] = {}
        self.list_ids: Dict[str, str] = {}
        self.broadcasts: Dict[str, str] = {}
        self.blocks: Dict[str, Dict[str, Any]] = {}
        self.costumes: List[Dict[str, Any]] = []
        self.sounds: List[Dict[str, Any]] = []
        self.procs: Dict[str, Tuple[str, List[str], List[str]]] = {}  # name -> (proccode, arg_names, arg_ids)
        self.visible = not is_stage
        self.x = 0
        self.y = 0
        self.size = 100
        self.direction = 90
        self.layer_order = 0
        self.volume = 100
        self._stack_cursor: List[Optional[str]] = []
        self._top_y = 0

    def _new_id(self) -> str:
        return self.project.new_id()

    # ---- Assets ----
    def add_costume_svg(self, name: str, svg_text: str, rcx: float, rcy: float) -> int:
        data = svg_text.encode("utf-8")
        md5 = hashlib.md5(data).hexdigest()
        md5ext = f"{md5}.svg"
        self.project.assets[md5ext] = data
        self.costumes.append({
            "name": name,
            "bitmapResolution": 1,
            "dataFormat": "svg",
            "assetId": md5,
            "md5ext": md5ext,
            "rotationCenterX": rcx,
            "rotationCenterY": rcy,
        })
        return len(self.costumes)  # 1-based Scratch costume index

    def add_costume_png(
        self, name: str, png_bytes: bytes, rcx: float, rcy: float, bitmap_resolution: int = 2
    ) -> int:
        md5 = hashlib.md5(png_bytes).hexdigest()
        md5ext = f"{md5}.png"
        self.project.assets[md5ext] = png_bytes
        self.costumes.append({
            "name": name,
            "bitmapResolution": bitmap_resolution,
            "dataFormat": "png",
            "assetId": md5,
            "md5ext": md5ext,
            "rotationCenterX": rcx,
            "rotationCenterY": rcy,
        })
        return len(self.costumes)

    def add_sound_wav(self, name: str, wav_bytes: bytes, rate: int, sample_count: int) -> None:
        md5 = hashlib.md5(wav_bytes).hexdigest()
        md5ext = f"{md5}.wav"
        self.project.assets[md5ext] = wav_bytes
        self.sounds.append({
            "name": name,
            "assetId": md5,
            "dataFormat": "wav",
            "format": "",
            "rate": rate,
            "sampleCount": sample_count,
            "md5ext": md5ext,
        })

    # ---- Variables & Lists ----
    def var(self, name: str, init: Any = 0) -> Expr:
        if name in self.var_ids:
            return Expr("var", (name, self.var_ids[name]))
        if not self.is_stage and name in self.project.stage.var_ids:
            return Expr("var", (name, self.project.stage.var_ids[name]))
        vid = self._new_id()
        self.var_ids[name] = vid
        self.variables[vid] = [name, init]
        return Expr("var", (name, vid))

    def get_var_ref(self, name: str) -> Tuple[str, str]:
        if name in self.var_ids:
            return (name, self.var_ids[name])
        if not self.is_stage and name in self.project.stage.var_ids:
            return (name, self.project.stage.var_ids[name])
        # Auto-create local variable
        vid = self._new_id()
        self.var_ids[name] = vid
        self.variables[vid] = [name, 0]
        return (name, vid)

    def lst(self, name: str, init: Optional[List[Any]] = None) -> str:
        if name in self.list_ids:
            return name
        if not self.is_stage and name in self.project.stage.list_ids:
            return name
        lid = self._new_id()
        self.list_ids[name] = lid
        self.lists[lid] = [name, list(init) if init is not None else []]
        return name

    def get_list_ref(self, name: str) -> Tuple[str, str]:
        if name in self.list_ids:
            return (name, self.list_ids[name])
        if not self.is_stage and name in self.project.stage.list_ids:
            return (name, self.project.stage.list_ids[name])
        lid = self._new_id()
        self.list_ids[name] = lid
        self.lists[lid] = [name, []]
        return (name, lid)

    def item(self, list_name: str, idx: Any) -> Expr:
        lname, lid = self.get_list_ref(list_name)
        return Expr("block", ("data_itemoflist", {"INDEX": ensure_expr(idx)}, {"LIST": [lname, lid]}))

    def item_num_of(self, val: Any, list_name: str) -> Expr:
        lname, lid = self.get_list_ref(list_name)
        return Expr("block", ("data_itemnumoflist", {"ITEM": ensure_expr(val)}, {"LIST": [lname, lid]}))

    def list_len(self, list_name: str) -> Expr:
        lname, lid = self.get_list_ref(list_name)
        return Expr("block", ("data_lengthoflist", {}, {"LIST": [lname, lid]}))

    def arg(self, name: str) -> Expr:
        return Expr("arg", name)

    # ---- Low-level block emission ----
    def _emit_expr(self, expr: Expr, parent_id: str, input_type: int = 4) -> List[Any]:
        """Compile an Expr into a Scratch 3 input array [shadow_status, val, ...]."""
        if expr.kind == "lit":
            v = expr.data
            if isinstance(v, bool):
                v = "true" if v else "false"
            if input_type == 10:
                return [1, [10, str(v)]]
            elif input_type == 9:
                return [1, [9, str(v)]]
            else:
                return [1, [input_type, str(v)]]

        if expr.kind == "var":
            vname, vid = expr.data
            return [3, [12, vname, vid], [input_type, "0" if input_type != 10 else ""]]

        if expr.kind == "arg":
            bid = self._new_id()
            self.blocks[bid] = {
                "opcode": "argument_reporter_string_number",
                "next": None,
                "parent": parent_id,
                "inputs": {},
                "fields": {"VALUE": [expr.data, None]},
                "shadow": False,
                "topLevel": False,
            }
            return [3, bid, [input_type, "0" if input_type != 10 else ""]]

        if expr.kind == "key_pressed":
            bid = self._new_id()
            menu_id = self._new_id()
            self.blocks[menu_id] = {
                "opcode": "sensing_keyoptions",
                "next": None,
                "parent": bid,
                "inputs": {},
                "fields": {"KEY_OPTION": [expr.data, None]},
                "shadow": True,
                "topLevel": False,
            }
            self.blocks[bid] = {
                "opcode": "sensing_keypressed",
                "next": None,
                "parent": parent_id,
                "inputs": {"KEY_OPTION": [1, menu_id]},
                "fields": {},
                "shadow": False,
                "topLevel": False,
            }
            return [2, bid]

        if expr.kind == "block":
            opcode, inputs_map, fields_map = expr.data
            bid = self._new_id()
            compiled_inputs: Dict[str, Any] = {}
            is_bool_op = opcode in ("operator_lt", "operator_gt", "operator_equals",
                                    "operator_and", "operator_or", "operator_not",
                                    "sensing_mousedown")
            for k, sub_expr in inputs_map.items():
                if opcode in ("operator_and", "operator_or", "operator_not"):
                    compiled_inputs[k] = self._emit_bool(sub_expr, bid)
                elif opcode in ("operator_join", "operator_length", "operator_equals", "operator_lt", "operator_gt", "data_itemnumoflist"):
                    compiled_inputs[k] = self._emit_expr(sub_expr, bid, 10)
                elif opcode == "operator_letter_of":
                    compiled_inputs[k] = self._emit_expr(sub_expr, bid, 6 if k == "LETTER" else 10)
                elif opcode == "data_itemoflist":
                    compiled_inputs[k] = self._emit_expr(sub_expr, bid, 7)
                else:
                    compiled_inputs[k] = self._emit_expr(sub_expr, bid, 4)
            self.blocks[bid] = {
                "opcode": opcode,
                "next": None,
                "parent": parent_id,
                "inputs": compiled_inputs,
                "fields": fields_map,
                "shadow": False,
                "topLevel": False,
            }
            if is_bool_op:
                return [2, bid]
            return [3, bid, [input_type, "0" if input_type != 10 else ""]]

        raise ValueError(f"Unknown expr kind: {expr.kind}")

    def _emit_bool(self, expr: Expr, parent_id: str) -> List[Any]:
        res = self._emit_expr(expr, parent_id, 10)
        if res[0] == 2:
            return res
        # If someone passed a non-boolean reporter, compare = true
        return self._emit_expr(expr.eq("true"), parent_id, 10)

    # ---- Statement List Builder ----
    def build_stack(self, parent_id: Optional[str], stmts: List[Dict[str, Any]]) -> Optional[str]:
        """Link a list of pre-created statement blocks under parent_id and return head ID."""
        if not stmts:
            return None
        prev_id = parent_id
        head_id = None
        for blk_id in stmts:
            if head_id is None:
                head_id = blk_id
            self.blocks[blk_id]["parent"] = prev_id
            if prev_id is not None and prev_id != parent_id:
                self.blocks[prev_id]["next"] = blk_id
            prev_id = blk_id
        return head_id


class BlockWriter:
    """Ergonomic imperative statement writer for a Scratch script/substack."""

    def __init__(self, target: TargetBuilder):
        self.t = target
        self.stmts: List[str] = []

    def _add(self, opcode: str, inputs: Dict[str, Any], fields: Dict[str, Any], mutation: Optional[Dict[str, Any]] = None) -> str:
        bid = self.t._new_id()
        blk: Dict[str, Any] = {
            "opcode": opcode,
            "next": None,
            "parent": None,
            "inputs": inputs,
            "fields": fields,
            "shadow": False,
            "topLevel": False,
        }
        if mutation is not None:
            blk["mutation"] = mutation
        self.t.blocks[bid] = blk
        self.stmts.append(bid)
        return bid

    def set_var(self, name: str, val: Any) -> None:
        vname, vid = self.t.get_var_ref(name)
        bid = self.t._new_id()
        inp = {"VALUE": self.t._emit_expr(ensure_expr(val), bid, 10)}
        self.t.blocks[bid] = {
            "opcode": "data_setvariableto",
            "next": None, "parent": None,
            "inputs": inp,
            "fields": {"VARIABLE": [vname, vid]},
            "shadow": False, "topLevel": False,
        }
        self.stmts.append(bid)

    def change_var(self, name: str, delta: Any) -> None:
        vname, vid = self.t.get_var_ref(name)
        bid = self.t._new_id()
        inp = {"VALUE": self.t._emit_expr(ensure_expr(delta), bid, 4)}
        self.t.blocks[bid] = {
            "opcode": "data_changevariableby",
            "next": None, "parent": None,
            "inputs": inp,
            "fields": {"VARIABLE": [vname, vid]},
            "shadow": False, "topLevel": False,
        }
        self.stmts.append(bid)

    def delete_all(self, list_name: str) -> None:
        lname, lid = self.t.get_list_ref(list_name)
        self._add("data_deletealloflist", {}, {"LIST": [lname, lid]})

    def delete_item(self, list_name: str, idx: Any) -> None:
        lname, lid = self.t.get_list_ref(list_name)
        bid = self.t._new_id()
        inp = {"INDEX": self.t._emit_expr(ensure_expr(idx), bid, 7)}
        self.t.blocks[bid] = {
            "opcode": "data_deleteoflist",
            "next": None, "parent": None,
            "inputs": inp,
            "fields": {"LIST": [lname, lid]},
            "shadow": False, "topLevel": False,
        }
        self.stmts.append(bid)

    def add_to_list(self, list_name: str, val: Any) -> None:
        lname, lid = self.t.get_list_ref(list_name)
        bid = self.t._new_id()
        inp = {"ITEM": self.t._emit_expr(ensure_expr(val), bid, 10)}
        self.t.blocks[bid] = {
            "opcode": "data_addtolist",
            "next": None, "parent": None,
            "inputs": inp,
            "fields": {"LIST": [lname, lid]},
            "shadow": False, "topLevel": False,
        }
        self.stmts.append(bid)

    def replace_item(self, list_name: str, idx: Any, val: Any) -> None:
        lname, lid = self.t.get_list_ref(list_name)
        bid = self.t._new_id()
        inp = {
            "INDEX": self.t._emit_expr(ensure_expr(idx), bid, 7),
            "ITEM": self.t._emit_expr(ensure_expr(val), bid, 10),
        }
        self.t.blocks[bid] = {
            "opcode": "data_replaceitemoflist",
            "next": None, "parent": None,
            "inputs": inp,
            "fields": {"LIST": [lname, lid]},
            "shadow": False, "topLevel": False,
        }
        self.stmts.append(bid)

    # ---- Control Flow ----
    def if_(self, cond: Expr, body_fn) -> None:
        bid = self.t._new_id()
        sub = BlockWriter(self.t)
        body_fn(sub)
        head = self.t.build_stack(bid, sub.stmts)
        inp: Dict[str, Any] = {"CONDITION": self.t._emit_bool(cond, bid)}
        if head is not None:
            inp["SUBSTACK"] = [2, head]
        self.t.blocks[bid] = {
            "opcode": "control_if",
            "next": None, "parent": None,
            "inputs": inp, "fields": {},
            "shadow": False, "topLevel": False,
        }
        self.stmts.append(bid)

    def if_else(self, cond: Expr, then_fn, else_fn) -> None:
        bid = self.t._new_id()
        sub1 = BlockWriter(self.t)
        then_fn(sub1)
        head1 = self.t.build_stack(bid, sub1.stmts)
        sub2 = BlockWriter(self.t)
        else_fn(sub2)
        head2 = self.t.build_stack(bid, sub2.stmts)
        inp: Dict[str, Any] = {"CONDITION": self.t._emit_bool(cond, bid)}
        if head1 is not None:
            inp["SUBSTACK"] = [2, head1]
        if head2 is not None:
            inp["SUBSTACK2"] = [2, head2]
        self.t.blocks[bid] = {
            "opcode": "control_if_else",
            "next": None, "parent": None,
            "inputs": inp, "fields": {},
            "shadow": False, "topLevel": False,
        }
        self.stmts.append(bid)

    def repeat(self, times: Any, body_fn) -> None:
        bid = self.t._new_id()
        sub = BlockWriter(self.t)
        body_fn(sub)
        head = self.t.build_stack(bid, sub.stmts)
        inp: Dict[str, Any] = {"TIMES": self.t._emit_expr(ensure_expr(times), bid, 6)}
        if head is not None:
            inp["SUBSTACK"] = [2, head]
        self.t.blocks[bid] = {
            "opcode": "control_repeat",
            "next": None, "parent": None,
            "inputs": inp, "fields": {},
            "shadow": False, "topLevel": False,
        }
        self.stmts.append(bid)

    def repeat_until(self, cond: Expr, body_fn) -> None:
        bid = self.t._new_id()
        sub = BlockWriter(self.t)
        body_fn(sub)
        head = self.t.build_stack(bid, sub.stmts)
        inp: Dict[str, Any] = {"CONDITION": self.t._emit_bool(cond, bid)}
        if head is not None:
            inp["SUBSTACK"] = [2, head]
        self.t.blocks[bid] = {
            "opcode": "control_repeat_until",
            "next": None, "parent": None,
            "inputs": inp, "fields": {},
            "shadow": False, "topLevel": False,
        }
        self.stmts.append(bid)

    def forever(self, body_fn) -> None:
        bid = self.t._new_id()
        sub = BlockWriter(self.t)
        body_fn(sub)
        head = self.t.build_stack(bid, sub.stmts)
        inp: Dict[str, Any] = {}
        if head is not None:
            inp["SUBSTACK"] = [2, head]
        self.t.blocks[bid] = {
            "opcode": "control_forever",
            "next": None, "parent": None,
            "inputs": inp, "fields": {},
            "shadow": False, "topLevel": False,
        }
        self.stmts.append(bid)

    def stop_this_script(self) -> None:
        self._add("control_stop", {}, {"STOP_OPTION": ["this script", None]},
                  mutation={"tagName": "mutation", "children": [], "hasnext": "false"})

    def wait(self, secs: Any) -> None:
        bid = self.t._new_id()
        inp = {"DURATION": self.t._emit_expr(ensure_expr(secs), bid, 5)}
        self.t.blocks[bid] = {
            "opcode": "control_wait",
            "next": None, "parent": None,
            "inputs": inp, "fields": {},
            "shadow": False, "topLevel": False,
        }
        self.stmts.append(bid)

    # ---- Motion / Looks / Pen / Events / Sound ----
    def goto(self, x: Any, y: Any) -> None:
        bid = self.t._new_id()
        inp = {
            "X": self.t._emit_expr(ensure_expr(x), bid, 4),
            "Y": self.t._emit_expr(ensure_expr(y), bid, 4),
        }
        self.t.blocks[bid] = {
            "opcode": "motion_gotoxy",
            "next": None, "parent": None,
            "inputs": inp, "fields": {},
            "shadow": False, "topLevel": False,
        }
        self.stmts.append(bid)

    def point_in_direction(self, deg: Any) -> None:
        bid = self.t._new_id()
        inp = {"DIRECTION": self.t._emit_expr(ensure_expr(deg), bid, 8)}
        self.t.blocks[bid] = {
            "opcode": "motion_pointindirection",
            "next": None, "parent": None,
            "inputs": inp, "fields": {},
            "shadow": False, "topLevel": False,
        }
        self.stmts.append(bid)

    def set_rotation_style(self, style: str = "left-right") -> None:
        bid = self.t._new_id()
        self.t.blocks[bid] = {
            "opcode": "motion_setrotationstyle",
            "next": None, "parent": None,
            "inputs": {}, "fields": {"STYLE": [style, None]},
            "shadow": False, "topLevel": False,
        }
        self.stmts.append(bid)

    def set_size(self, pct: Any) -> None:
        bid = self.t._new_id()
        inp = {"SIZE": self.t._emit_expr(ensure_expr(pct), bid, 4)}
        self.t.blocks[bid] = {
            "opcode": "looks_setsizeto",
            "next": None, "parent": None,
            "inputs": inp, "fields": {},
            "shadow": False, "topLevel": False,
        }
        self.stmts.append(bid)

    def switch_costume(self, costume: Any) -> None:
        bid = self.t._new_id()
        if isinstance(costume, int):
            cname = self.t.costumes[costume - 1]["name"]
            menu_id = self.t._new_id()
            self.t.blocks[menu_id] = {
                "opcode": "looks_costume",
                "next": None, "parent": bid,
                "inputs": {}, "fields": {"COSTUME": [cname, None]},
                "shadow": True, "topLevel": False,
            }
            inp = {"COSTUME": [1, menu_id]}
        elif isinstance(costume, str):
            menu_id = self.t._new_id()
            self.t.blocks[menu_id] = {
                "opcode": "looks_costume",
                "next": None, "parent": bid,
                "inputs": {}, "fields": {"COSTUME": [costume, None]},
                "shadow": True, "topLevel": False,
            }
            inp = {"COSTUME": [1, menu_id]}
        else:
            # Dynamic Expr costume index (1-based)
            menu_id = self.t._new_id()
            first_cos = self.t.costumes[0]["name"] if self.t.costumes else "costume1"
            self.t.blocks[menu_id] = {
                "opcode": "looks_costume",
                "next": None, "parent": bid,
                "inputs": {}, "fields": {"COSTUME": [first_cos, None]},
                "shadow": True, "topLevel": False,
            }
            em = self.t._emit_expr(ensure_expr(costume), bid, 10)
            inp = {"COSTUME": [3, em[1], menu_id]}
        self.t.blocks[bid] = {
            "opcode": "looks_switchcostumeto",
            "next": None, "parent": None,
            "inputs": inp, "fields": {},
            "shadow": False, "topLevel": False,
        }
        self.stmts.append(bid)

    def set_effect(self, effect: str, val: Any) -> None:
        bid = self.t._new_id()
        inp = {"VALUE": self.t._emit_expr(ensure_expr(val), bid, 4)}
        self.t.blocks[bid] = {
            "opcode": "looks_seteffectto",
            "next": None, "parent": None,
            "inputs": inp, "fields": {"EFFECT": [effect, None]},
            "shadow": False, "topLevel": False,
        }
        self.stmts.append(bid)

    def clear_effects(self) -> None:
        self._add("looks_cleargraphiceffects", {}, {})

    def show(self) -> None:
        self._add("looks_show", {}, {})

    def hide(self) -> None:
        self._add("looks_hide", {}, {})

    def go_front_layer(self) -> None:
        self._add("looks_gotofrontback", {}, {"FRONT_BACK": ["front", None]})

    def pen_clear(self) -> None:
        self._add("pen_clear", {}, {})

    def pen_stamp(self) -> None:
        self._add("pen_stamp", {}, {})

    def pen_down(self) -> None:
        self._add("pen_penDown", {}, {})

    def pen_up(self) -> None:
        self._add("pen_penUp", {}, {})

    def pen_size(self, sz: Any) -> None:
        bid = self.t._new_id()
        inp = {"SIZE": self.t._emit_expr(ensure_expr(sz), bid, 4)}
        self.t.blocks[bid] = {
            "opcode": "pen_setPenSizeTo",
            "next": None, "parent": None,
            "inputs": inp, "fields": {},
            "shadow": False, "topLevel": False,
        }
        self.stmts.append(bid)

    def pen_color_rgb(self, rgb_expr: Any) -> None:
        """Set pen color using a 24-bit integer RGB, #RRGGBB string, or dynamic numeric Expr."""
        bid = self.t._new_id()
        e = ensure_expr(rgb_expr)
        if e.kind == "lit":
            if isinstance(e.data, str) and e.data.startswith("#"):
                hex_col = e.data
            else:
                hex_col = f"#{int(e.data) & 0xFFFFFF:06x}"
            inp = {"COLOR": [1, [9, hex_col]]}
        else:
            em = self.t._emit_expr(e, bid, 10)
            inp = {"COLOR": [3, em[1], [9, "#000000"]]}
        self.t.blocks[bid] = {
            "opcode": "pen_setPenColorToColor",
            "next": None, "parent": None,
            "inputs": inp, "fields": {},
            "shadow": False, "topLevel": False,
        }
        self.stmts.append(bid)

    def pen_param(self, param: str, val: Any) -> None:
        bid = self.t._new_id()
        menu_id = self.t._new_id()
        self.t.blocks[menu_id] = {
            "opcode": "pen_menu_colorParam",
            "next": None, "parent": bid,
            "inputs": {}, "fields": {"colorParam": [param, None]},
            "shadow": True, "topLevel": False,
        }
        inp = {
            "COLOR_PARAM": [1, menu_id],
            "VALUE": self.t._emit_expr(ensure_expr(val), bid, 4),
        }
        self.t.blocks[bid] = {
            "opcode": "pen_setPenColorParamTo",
            "next": None, "parent": None,
            "inputs": inp, "fields": {},
            "shadow": False, "topLevel": False,
        }
        self.stmts.append(bid)

    def broadcast(self, msg: str) -> None:
        bid_msg = self.t.project.ensure_broadcast(msg)
        bid = self.t._new_id()
        self.t.blocks[bid] = {
            "opcode": "event_broadcast",
            "next": None, "parent": None,
            "inputs": {"BROADCAST_INPUT": [1, [11, msg, bid_msg]]},
            "fields": {},
            "shadow": False, "topLevel": False,
        }
        self.stmts.append(bid)

    def play_sound(self, sound_name: str) -> None:
        bid = self.t._new_id()
        menu_id = self.t._new_id()
        self.t.blocks[menu_id] = {
            "opcode": "sound_sounds_menu",
            "next": None, "parent": bid,
            "inputs": {}, "fields": {"SOUND_MENU": [sound_name, None]},
            "shadow": True, "topLevel": False,
        }
        self.t.blocks[bid] = {
            "opcode": "sound_play",
            "next": None, "parent": None,
            "inputs": {"SOUND_MENU": [1, menu_id]},
            "fields": {},
            "shadow": False, "topLevel": False,
        }
        self.stmts.append(bid)

    def play_sound_until_done(self, sound_name: str) -> None:
        bid = self.t._new_id()
        menu_id = self.t._new_id()
        self.t.blocks[menu_id] = {
            "opcode": "sound_sounds_menu",
            "next": None, "parent": bid,
            "inputs": {}, "fields": {"SOUND_MENU": [sound_name, None]},
            "shadow": True, "topLevel": False,
        }
        self.t.blocks[bid] = {
            "opcode": "sound_playuntildone",
            "next": None, "parent": None,
            "inputs": {"SOUND_MENU": [1, menu_id]},
            "fields": {},
            "shadow": False, "topLevel": False,
        }
        self.stmts.append(bid)

    def set_volume(self, vol: Any) -> None:
        bid = self.t._new_id()
        inp = {"VOLUME": self.t._emit_expr(ensure_expr(vol), bid, 4)}
        self.t.blocks[bid] = {
            "opcode": "sound_setvolumeto",
            "next": None, "parent": None,
            "inputs": inp, "fields": {},
            "shadow": False, "topLevel": False,
        }
        self.stmts.append(bid)

    def set_sound_effect(self, effect: str, val: Any) -> None:
        bid = self.t._new_id()
        inp = {"VALUE": self.t._emit_expr(ensure_expr(val), bid, 4)}
        self.t.blocks[bid] = {
            "opcode": "sound_seteffectto",
            "next": None, "parent": None,
            "inputs": inp, "fields": {"EFFECT": [effect, None]},
            "shadow": False, "topLevel": False,
        }
        self.stmts.append(bid)

    def reset_timer(self) -> None:
        self._add("sensing_resettimer", {}, {})

    def call(self, proc_name: str, *args: Any) -> None:
        proccode, arg_names, arg_ids = self.t.procs[proc_name]
        if len(args) != len(arg_ids):
            raise ValueError(f"Proc {proc_name} expects {len(arg_ids)} args, got {len(args)}")
        bid = self.t._new_id()
        inp: Dict[str, Any] = {}
        for aid, val in zip(arg_ids, args):
            inp[aid] = self.t._emit_expr(ensure_expr(val), bid, 10)
        self.t.blocks[bid] = {
            "opcode": "procedures_call",
            "next": None, "parent": None,
            "inputs": inp, "fields": {},
            "shadow": False, "topLevel": False,
            "mutation": {
                "tagName": "mutation",
                "children": [],
                "proccode": proccode,
                "argumentids": json.dumps(arg_ids),
                "warp": "true",
            },
        }
        self.stmts.append(bid)


class ProjectBuilder:
    """Top-level Scratch 3.0 project builder."""

    def __init__(self):
        self._id_counter = 0
        self.assets: Dict[str, bytes] = {}
        self.targets: List[TargetBuilder] = []
        self.stage = TargetBuilder(self, "Stage", is_stage=True)
        self.targets.append(self.stage)

    def new_id(self) -> str:
        self._id_counter += 1
        # Base-62 compact IDs safe for Scratch 3.0 JSON
        chars = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
        n = self._id_counter
        out = []
        while n > 0:
            n, r = divmod(n, len(chars))
            out.append(chars[r])
        return "b" + "".join(reversed(out))

    def ensure_broadcast(self, msg: str) -> str:
        for bid, m in self.stage.broadcasts.items():
            if m == msg:
                return bid
        bid = self.new_id()
        self.stage.broadcasts[bid] = msg
        return bid

    def add_sprite(self, name: str) -> TargetBuilder:
        t = TargetBuilder(self, name, is_stage=False)
        t.layer_order = len(self.targets)
        self.targets.append(t)
        return t

    def declare_proc(self, target: TargetBuilder, name: str, arg_names: List[str], warp: bool = True) -> None:
        proccode = name + (" " + " ".join(["%s"] * len(arg_names)) if arg_names else "")
        arg_ids = [self.new_id() for _ in arg_names]
        target.procs[name] = (proccode, arg_names, arg_ids)

    def define_proc(self, target: TargetBuilder, name: str, body_fn, warp: bool = True) -> None:
        proccode, arg_names, arg_ids = target.procs[name]
        def_id = self.new_id()
        proto_id = self.new_id()
        proto_inputs: Dict[str, Any] = {}
        for aname, aid in zip(arg_names, arg_ids):
            rep_id = self.new_id()
            target.blocks[rep_id] = {
                "opcode": "argument_reporter_string_number",
                "next": None, "parent": proto_id,
                "inputs": {}, "fields": {"VALUE": [aname, None]},
                "shadow": True, "topLevel": False,
            }
            proto_inputs[aid] = [1, rep_id]

        target.blocks[proto_id] = {
            "opcode": "procedures_prototype",
            "next": None, "parent": def_id,
            "inputs": proto_inputs, "fields": {},
            "shadow": True, "topLevel": False,
            "mutation": {
                "tagName": "mutation",
                "children": [],
                "proccode": proccode,
                "argumentids": json.dumps(arg_ids),
                "argumentnames": json.dumps(arg_names),
                "argumentdefaults": json.dumps([""] * len(arg_names)),
                "warp": "true" if warp else "false",
            },
        }
        w = BlockWriter(target)
        body_fn(w)
        head = target.build_stack(def_id, w.stmts)
        target.blocks[def_id] = {
            "opcode": "procedures_definition",
            "next": head, "parent": None,
            "inputs": {"custom_block": [1, proto_id]},
            "fields": {},
            "shadow": False, "topLevel": True,
            "x": 0, "y": target._top_y,
        }
        target._top_y += 280

    def when_flag_clicked(self, target: TargetBuilder, body_fn) -> None:
        hat_id = self.new_id()
        w = BlockWriter(target)
        body_fn(w)
        head = target.build_stack(hat_id, w.stmts)
        target.blocks[hat_id] = {
            "opcode": "event_whenflagclicked",
            "next": head, "parent": None,
            "inputs": {}, "fields": {},
            "shadow": False, "topLevel": True,
            "x": 600, "y": target._top_y,
        }
        target._top_y += 240

    def when_broadcast(self, target: TargetBuilder, msg: str, body_fn) -> None:
        bid_msg = self.ensure_broadcast(msg)
        hat_id = self.new_id()
        w = BlockWriter(target)
        body_fn(w)
        head = target.build_stack(hat_id, w.stmts)
        target.blocks[hat_id] = {
            "opcode": "event_whenbroadcastreceived",
            "next": head, "parent": None,
            "inputs": {}, "fields": {"BROADCAST_OPTION": [msg, bid_msg]},
            "shadow": False, "topLevel": True,
            "x": 600, "y": target._top_y,
        }
        target._top_y += 240

    def to_project_json(self) -> Dict[str, Any]:
        targets_json = []
        for idx, t in enumerate(self.targets):
            obj: Dict[str, Any] = {
                "isStage": t.is_stage,
                "name": t.name,
                "variables": t.variables,
                "lists": t.lists,
                "broadcasts": t.broadcasts,
                "blocks": t.blocks,
                "comments": {},
                "currentCostume": 0,
                "costumes": t.costumes,
                "sounds": t.sounds,
                "volume": t.volume,
                "layerOrder": idx,
            }
            if t.is_stage:
                obj["tempo"] = 60
                obj["videoTransparency"] = 50
                obj["videoState"] = "on"
                obj["textToSpeechLanguage"] = None
            else:
                obj["visible"] = t.visible
                obj["x"] = t.x
                obj["y"] = t.y
                obj["size"] = t.size
                obj["direction"] = t.direction
                obj["draggable"] = False
                obj["rotationStyle"] = "all around"
            targets_json.append(obj)

        return {
            "targets": targets_json,
            "monitors": [],
            "extensions": ["pen"],
            "meta": {
                "semver": "3.0.0",
                "vm": "0.2.0",
                "agent": "",
            },
        }

    def save_sb3(self, out_path: str, check_size: bool = True) -> Dict[str, Any]:
        proj = self.to_project_json()
        self.validate(proj, check_size=check_size)
        parent_dir = os.path.dirname(os.path.abspath(out_path))
        if parent_dir:
            os.makedirs(parent_dir, exist_ok=True)
        with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as z:
            z.writestr("project.json", json.dumps(proj, separators=(",", ":")))
            for fname, data in self.assets.items():
                z.writestr(fname, data)
        return proj

    def validate(self, proj: Dict[str, Any], check_size: bool = True) -> None:
        """Rigorous integrity + strict native vanilla Scratch 3.0 sb3_schema.json checks."""
        import io
        import re
        import xml.etree.ElementTree as ET
        from PIL import Image

        color_re = re.compile(r"^#[0-9a-fA-F]{6}$")
        std_exts = {
            "pen", "music", "videoSensing", "text2speech", "translate",
            "makeymakey", "microbit", "ev3", "boost", "wedo2", "gdxfor",
        }
        bool_ops = {
            "operator_equals", "operator_lt", "operator_gt",
            "operator_and", "operator_or", "operator_not",
            "operator_contains",
            "sensing_keypressed", "sensing_mousedown",
            "sensing_touchingobject", "sensing_touchingcolor",
            "sensing_coloristouchingcolor", "data_listcontainsitem",
        }

        assert len(proj.get("monitors", [])) == 0, f"Visible monitors found: {len(proj.get('monitors', []))}"
        for ext in proj.get("extensions", []):
            assert ext in std_exts, f"Non-vanilla Scratch 3.0 extension: {ext!r}"
        agent = str(proj.get("meta", {}).get("agent", ""))
        assert "turbowarp" not in agent.lower(), f"TurboWarp meta.agent rejected: {agent!r}"

        if check_size:
            pj_bytes = len(json.dumps(proj, separators=(",", ":")).encode("utf-8"))
            assert pj_bytes < 5_242_880, f"project.json exceeds 5.0 MiB (5,242,880 B): {pj_bytes:,} B"

        stage_vars = set(proj["targets"][0]["variables"].keys())
        stage_lists = set(proj["targets"][0]["lists"].keys())
        for t in proj["targets"]:
            tname = t["name"]
            for cobj in t.get("comments", {}).values():
                txt = str(cobj.get("text", "")).lower()
                assert "_twconfig_" not in txt and "turbowarp" not in txt, f"{tname}: TurboWarp comment rejected"
            for lval in t["lists"].values():
                assert len(lval[1]) <= 200_000, f"{tname}: list exceeds 200,000 items ({len(lval[1])})"
            assert len(t["costumes"]) >= 1, f"Target {tname} has no costumes"
            for c in t["costumes"]:
                assert c["md5ext"] in self.assets, f"Missing costume asset {c['md5ext']}"
                assert "bitmapResolution" in c, f"Missing bitmapResolution on {c['name']}"
                raw_asset = self.assets[c["md5ext"]]
                if c["dataFormat"] == "svg":
                    root = ET.fromstring(raw_asset)
                    assert root.tag.split("}")[-1].lower() == "svg", f"Invalid SVG root tag in {c['md5ext']}: {root.tag}"
                elif c["dataFormat"] == "png":
                    im = Image.open(io.BytesIO(raw_asset))
                    im.verify()
                    im2 = Image.open(io.BytesIO(raw_asset))
                    im2.load()
                    assert im2.width > 0 and im2.height > 0, f"Zero-dimension PNG {c['md5ext']}"
            for s in t["sounds"]:
                assert s["md5ext"] in self.assets, f"Missing sound asset {s['md5ext']}"
                assert "format" in s, f"Missing format on {s['name']}"
            blocks = t["blocks"]
            valid_vars = stage_vars | set(t["variables"].keys())
            valid_lists = stage_lists | set(t["lists"].keys())
            defined_procs = set()
            for bid, b in blocks.items():
                op = b.get("opcode", "")
                assert not op.startswith("tw_"), f"{tname}: TurboWarp opcode rejected: {op}"
                if op == "procedures_prototype":
                    defined_procs.add(b["mutation"]["proccode"])
            for bid, b in blocks.items():
                op = b.get("opcode", "")
                if op == "procedures_definition":
                    cb_inp = b.get("inputs", {}).get("custom_block")
                    assert isinstance(cb_inp, list) and len(cb_inp) >= 2 and cb_inp[1] in blocks, f"{tname}: broken custom_block on {bid}"
                    assert blocks[cb_inp[1]].get("opcode") == "procedures_prototype", f"{tname}: custom_block not prototype on {bid}"
                elif op == "procedures_call":
                    pc = b["mutation"]["proccode"]
                    assert pc in defined_procs, f"{tname}: undefined procedure call {pc!r}"
                    for aname, aval in b.get("inputs", {}).items():
                        if isinstance(aval, list) and len(aval) >= 2 and isinstance(aval[1], str):
                            child = blocks.get(aval[1], {})
                            assert child.get("opcode") not in bool_ops, (
                                f"{tname}: boolean reporter {child.get('opcode')} passed to proc {pc!r} arg {aname}"
                            )
                if b["next"] is not None:
                    assert b["next"] in blocks, f"{tname}: broken next {b['next']} on {bid}"
                if b["parent"] is not None:
                    assert b["parent"] in blocks, f"{tname}: broken parent {b['parent']} on {bid}"
                for k, v in b["inputs"].items():
                    assert isinstance(v, list) and v[0] in (1, 2, 3), f"{tname}: bad input {k}={v} on {bid}"
                    if v[0] == 3:
                        assert len(v) == 3, f"{tname}: status 3 len != 3 on {bid}"
                        if isinstance(v[1], list):
                            assert v[1][0] in (12, 13), f"{tname}: status 3 slot 1 literal {v} on {bid}"
                    for elem in v[1:]:
                        if isinstance(elem, str):
                            assert elem in blocks, f"{tname}: broken input {k}->{elem} on {bid}"
                        elif isinstance(elem, list):
                            if elem[0] == 9:
                                assert isinstance(elem[1], str) and color_re.match(elem[1]), (
                                    f"{tname}: invalid color primitive {elem} on {bid}"
                                )
                            elif elem[0] == 12:
                                assert elem[2] in valid_vars, f"{tname}: missing var {elem} on {bid}"
                if "VARIABLE" in b["fields"]:
                    assert b["fields"]["VARIABLE"][1] in valid_vars, f"{tname}: missing var field on {bid}"
                if "LIST" in b["fields"]:
                    assert b["fields"]["LIST"][1] in valid_lists, f"{tname}: missing list field on {bid}"
