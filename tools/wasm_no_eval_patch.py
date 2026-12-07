#!/usr/bin/env python3
"""
Patch Edge Impulse's WebAssembly export (edge-impulse-standalone.js, Emscripten + embind) so it needs no eval.

The phone web page runs under a content security policy that may forbid eval / new Function. Embind builds three
kinds of functions from strings: createNamedFunction (named wrappers), craftInvokerFunction (C++ call invokers)
and the emval method caller. They are replaced with closures that do the same work (the same approach as
Emscripten's own build without dynamic execution). Function names, which were cosmetic, are lost.

  python tools/wasm_no_eval_patch.py <in.js> <out.js>

Check: node --disallow-code-generation-from-strings must load and run the patched module (tools/webapp_check.js).
"""
import re
import sys

src = open(sys.argv[1]).read()


def replace_function(text, name, new_body):
    i = text.index(f"function {name}(")
    # the function ends at the first line that is exactly "    }" after its start (Emscripten's indentation)
    m = re.compile(r"\n    }\n").search(text, i)
    return text[:i] + new_body.strip() + "\n" + text[m.end() - 1:], text[i:m.end()]


NAMED = '''
function createNamedFunction(name, body) {
      // patched (no eval): the generated name was cosmetic
      return function() {
        "use strict";
        return body.apply(this, arguments);
      };
    }
'''

INVOKER = '''
function craftInvokerFunction(humanName, argTypes, classType, cppInvokerFunc, cppTargetFunc) {
      // patched (no eval): same steps as the generated invoker
      var argCount = argTypes.length;
      if (argCount < 2) {
        throwBindingError("argTypes array size mismatch! Must at least get return value and 'this' types!");
      }
      var isClassMethodFunc = (argTypes[1] !== null && classType !== null);
      var needsDestructorStack = false;
      for (var i = 1; i < argTypes.length; ++i) {
        if (argTypes[i] !== null && argTypes[i].destructorFunction === undefined) {
          needsDestructorStack = true;
          break;
        }
      }
      var returns = (argTypes[0].name !== "void");
      var expected = argCount - 2;
      return function() {
        if (arguments.length !== expected) {
          throwBindingError('function ' + humanName + ' called with ' + arguments.length + ' arguments, expected ' + expected + ' args!');
        }
        var destructors = needsDestructorStack ? [] : null;
        var invokerArgs = [cppTargetFunc];
        var thisWired;
        if (isClassMethodFunc) {
          thisWired = argTypes[1].toWireType(destructors, this);
          invokerArgs.push(thisWired);
        }
        var wired = new Array(expected);
        for (var j = 0; j < expected; ++j) {
          wired[j] = argTypes[j + 2].toWireType(destructors, arguments[j]);
          invokerArgs.push(wired[j]);
        }
        var rv = cppInvokerFunc.apply(null, invokerArgs);
        if (needsDestructorStack) {
          runDestructors(destructors);
        } else {
          for (var k = isClassMethodFunc ? 1 : 2; k < argTypes.length; ++k) {
            var p = (k === 1 ? thisWired : wired[k - 2]);
            if (argTypes[k].destructorFunction !== null) {
              argTypes[k].destructorFunction(p);
            }
          }
        }
        if (returns) {
          return argTypes[0].fromWireType(rv);
        }
      };
    }
'''

out, old1 = replace_function(src, "createNamedFunction", NAMED)
out, old2 = replace_function(out, "craftInvokerFunction", INVOKER)

# emval method caller: replace the string-built function with a closure
a = out.index('      var params = ["retType"];')
b = out.index("      var invokerFunction = new_(Function, params).apply(null, args);")
b_end = b + len("      var invokerFunction = new_(Function, params).apply(null, args);")
CALLER = '''      // patched (no eval): read the arguments, call the JS method, convert the result
      var invokerFunction = function(handle, name, destructors, args) {
        var offset = 0;
        var values = [];
        for (var i = 0; i < argCount - 1; ++i) {
          values.push(types[i + 1].readValueFromPointer(args + offset));
          offset += types[i + 1]['argPackAdvance'];
        }
        var rv = handle[name].apply(handle, values);
        for (var i = 0; i < argCount - 1; ++i) {
          if (types[i + 1]['deleteObject']) {
            types[i + 1].deleteObject(values[i]);
          }
        }
        if (!retType.isVoid) {
          return retType.toWireType(destructors, rv);
        }
      };'''
out = out[:a] + CALLER + out[b_end:]

left = [k for k in ("new Function(", "new_(Function") if k in out]
if left:
    sys.exit(f"still contains {left}")
open(sys.argv[2], "w").write(out)
print(f"patched: createNamedFunction ({len(old1)} chars), craftInvokerFunction ({len(old2)} chars), emval caller")
