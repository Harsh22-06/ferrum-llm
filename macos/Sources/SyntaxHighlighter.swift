import Foundation
import SwiftUI

@MainActor
enum SyntaxHighlighter {
    private enum Language: String {
        case rust
        case swift
        case python
        case javascript
        case cLike
        case json
        case shell
        case plain

        static func resolve(_ raw: String) -> Language {
            switch raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() {
            case "rs", "rust":
                return .rust
            case "swift":
                return .swift
            case "py", "python", "python3":
                return .python
            case "js", "jsx", "mjs", "cjs", "javascript", "ts", "tsx", "typescript":
                return .javascript
            case "c", "h", "cpp", "cc", "cxx", "hpp", "m", "mm", "objc", "metal", "msl", "glsl", "wgsl":
                return .cLike
            case "json", "jsonc":
                return .json
            case "sh", "bash", "zsh", "shell":
                return .shell
            default:
                return .plain
            }
        }
    }

    private struct CacheKey: Hashable {
        let language: String
        let code: String
    }

    private static var cache: [CacheKey: AttributedString] = [:]
    private static var cacheOrder: [CacheKey] = []
    private static let maxCacheEntries = 256

    // Subtle, understated dark-mode syntax palette
    private static let baseColor = Color.white.opacity(0.90)
    private static let commentColor = Color.white.opacity(0.42)
    private static let stringColor = Color(red: 0.56, green: 0.86, blue: 0.66)
    private static let jsonKeyColor = Color(red: 0.52, green: 0.82, blue: 0.96)
    private static let keywordColor = Color(red: 0.78, green: 0.66, blue: 0.98)
    private static let typeColor = Color(red: 0.96, green: 0.80, blue: 0.48)
    private static let numberColor = Color(red: 0.96, green: 0.64, blue: 0.46)

    static func displayLanguage(_ raw: String) -> String {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.isEmpty { return "code" }
        switch trimmed.lowercased() {
        case "rs": return "rust"
        case "py", "python3": return "python"
        case "js", "mjs", "cjs": return "javascript"
        case "ts": return "typescript"
        case "msl": return "metal"
        case "sh": return "shell"
        default: return trimmed.lowercased()
        }
    }

    static func highlight(code: String, language rawLanguage: String) -> AttributedString {
        guard !code.isEmpty else { return AttributedString() }
        let normalized = rawLanguage.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let key = CacheKey(language: normalized, code: code)
        if let cached = cache[key] {
            return cached
        }

        let lang = Language.resolve(normalized)
        let rendered: AttributedString
        if lang == .plain || code.utf8.count > 120_000 {
            var plain = AttributedString(code)
            plain.foregroundColor = baseColor
            rendered = plain
        } else {
            rendered = tokenize(code: code, language: lang)
        }

        cache[key] = rendered
        cacheOrder.append(key)
        if cacheOrder.count > maxCacheEntries {
            let oldest = cacheOrder.removeFirst()
            cache.removeValue(forKey: oldest)
        }
        return rendered
    }

    private static func tokenize(code: String, language: Language) -> AttributedString {
        var result = AttributedString()
        let end = code.endIndex
        var i = code.startIndex
        var plainStart = i

        func flushPlain(upTo target: String.Index) {
            guard plainStart < target else { return }
            var piece = AttributedString(code[plainStart..<target])
            piece.foregroundColor = baseColor
            result.append(piece)
            plainStart = target
        }

        func emit(_ range: Range<String.Index>, color: Color) {
            flushPlain(upTo: range.lowerBound)
            var piece = AttributedString(code[range])
            piece.foregroundColor = color
            result.append(piece)
            plainStart = range.upperBound
        }

        let kwSet = keywords(for: language)
        let builtinSet = builtinTypes(for: language)
        let literalSet = literals(for: language)
        let supportsSlashComments = (language == .rust || language == .swift || language == .javascript || language == .cLike || language == .json)
        let supportsHashComments = (language == .python || language == .shell)

        while i < end {
            let ch = code[i]

            // Line comment `//` or block comment `/* ... */`
            if supportsSlashComments && ch == "/" {
                let next = code.index(after: i)
                if next < end && code[next] == "/" {
                    var j = code.index(after: next)
                    while j < end && code[j] != "\n" {
                        j = code.index(after: j)
                    }
                    emit(i..<j, color: commentColor)
                    i = j
                    continue
                } else if next < end && code[next] == "*" {
                    var j = code.index(after: next)
                    while j < end {
                        let afterJ = code.index(after: j)
                        if code[j] == "*" && afterJ < end && code[afterJ] == "/" {
                            j = code.index(after: afterJ)
                            break
                        }
                        j = afterJ
                    }
                    emit(i..<j, color: commentColor)
                    i = j
                    continue
                }
            }

            // Hash comment `#` (Python / Shell) or C/Metal preprocessor `#include` / Rust attribute `#[...]`
            if ch == "#" {
                if supportsHashComments {
                    var j = code.index(after: i)
                    while j < end && code[j] != "\n" {
                        j = code.index(after: j)
                    }
                    emit(i..<j, color: commentColor)
                    i = j
                    continue
                } else if language == .cLike {
                    var j = code.index(after: i)
                    while j < end && (code[j].isLetter || code[j] == "_") {
                        j = code.index(after: j)
                    }
                    if j > code.index(after: i) {
                        emit(i..<j, color: keywordColor)
                        i = j
                        continue
                    }
                } else if language == .rust {
                    let next = code.index(after: i)
                    if next < end && (code[next] == "[" || code[next] == "!") {
                        var j = next
                        var depth = 0
                        while j < end && code[j] != "\n" {
                            if code[j] == "[" { depth += 1 }
                            else if code[j] == "]" {
                                depth -= 1
                                j = code.index(after: j)
                                if depth <= 0 { break }
                                continue
                            }
                            j = code.index(after: j)
                        }
                        emit(i..<j, color: typeColor)
                        i = j
                        continue
                    }
                }
            }

            // `@attribute` / `@decorator` in Swift, Python, TS/JS, ObjC
            if ch == "@" && (language == .swift || language == .python || language == .javascript || language == .cLike) {
                var j = code.index(after: i)
                while j < end && isIdentContinue(code[j]) {
                    j = code.index(after: j)
                }
                if j > code.index(after: i) {
                    emit(i..<j, color: typeColor)
                    i = j
                    continue
                }
            }

            // Double-quoted strings (including triple quotes in Python/Swift)
            if ch == "\"" {
                let start = i
                var j = code.index(after: i)
                let isTriple: Bool = {
                    guard language == .python || language == .swift else { return false }
                    if j < end && code[j] == "\"" {
                        let k = code.index(after: j)
                        return k < end && code[k] == "\""
                    }
                    return false
                }()

                if isTriple {
                    j = code.index(j, offsetBy: 2)
                    while j < end {
                        if code[j] == "\\" {
                            j = code.index(after: j)
                            if j < end { j = code.index(after: j) }
                            continue
                        }
                        if code[j] == "\"" {
                            let j1 = code.index(after: j)
                            if j1 < end && code[j1] == "\"" {
                                let j2 = code.index(after: j1)
                                if j2 < end && code[j2] == "\"" {
                                    j = code.index(after: j2)
                                    break
                                }
                            }
                        }
                        j = code.index(after: j)
                    }
                } else {
                    while j < end && code[j] != "\n" {
                        if code[j] == "\\" {
                            j = code.index(after: j)
                            if j < end { j = code.index(after: j) }
                            continue
                        }
                        let cur = code[j]
                        j = code.index(after: j)
                        if cur == "\"" { break }
                    }
                }

                let color: Color
                if language == .json {
                    var lookahead = j
                    while lookahead < end && (code[lookahead] == " " || code[lookahead] == "\t") {
                        lookahead = code.index(after: lookahead)
                    }
                    color = (lookahead < end && code[lookahead] == ":") ? jsonKeyColor : stringColor
                } else {
                    color = stringColor
                }
                emit(start..<j, color: color)
                i = j
                continue
            }

            // Single-quoted strings / char literals (avoid Rust lifetimes `'a` / `'static`)
            if ch == "'" && language != .json && language != .swift {
                let next = code.index(after: i)
                if language == .rust {
                    // Only treat as char literal if closing `'` appears within 1–2 chars (e.g. `'x'`, `'\n'`)
                    if let charEnd = matchCharLiteral(in: code, from: i) {
                        emit(i..<charEnd, color: stringColor)
                        i = charEnd
                        continue
                    }
                } else if language == .cLike {
                    if let charEnd = matchCharLiteral(in: code, from: i) {
                        emit(i..<charEnd, color: stringColor)
                        i = charEnd
                        continue
                    }
                } else if next < end {
                    var j = next
                    while j < end && code[j] != "\n" {
                        if code[j] == "\\" {
                            j = code.index(after: j)
                            if j < end { j = code.index(after: j) }
                            continue
                        }
                        let cur = code[j]
                        j = code.index(after: j)
                        if cur == "'" { break }
                    }
                    emit(i..<j, color: stringColor)
                    i = j
                    continue
                }
            }

            // JS/TS template strings `` `...` ``
            if ch == "`" && language == .javascript {
                var j = code.index(after: i)
                while j < end {
                    if code[j] == "\\" {
                        j = code.index(after: j)
                        if j < end { j = code.index(after: j) }
                        continue
                    }
                    let cur = code[j]
                    j = code.index(after: j)
                    if cur == "`" { break }
                }
                emit(i..<j, color: stringColor)
                i = j
                continue
            }

            // Numbers (must not be immediately preceded by an identifier character)
            if ch.isASCII && ch.isNumber {
                let prevIsIdent = i > code.startIndex && isIdentContinue(code[code.index(before: i)])
                if !prevIsIdent {
                    var j = code.index(after: i)
                    if ch == "0" && j < end && (code[j] == "x" || code[j] == "X" || code[j] == "b" || code[j] == "B" || code[j] == "o" || code[j] == "O") {
                        j = code.index(after: j)
                        while j < end && (code[j].isHexDigit || code[j] == "_") {
                            j = code.index(after: j)
                        }
                    } else {
                        var sawDot = false
                        while j < end {
                            let c = code[j]
                            if (c.isASCII && c.isNumber) || c == "_" {
                                j = code.index(after: j)
                            } else if c == "." && !sawDot {
                                let afterDot = code.index(after: j)
                                if afterDot < end && code[afterDot].isASCII && code[afterDot].isNumber {
                                    sawDot = true
                                    j = afterDot
                                } else {
                                    break
                                }
                            } else if c == "e" || c == "E" {
                                let afterE = code.index(after: j)
                                if afterE < end && (code[afterE] == "+" || code[afterE] == "-" || (code[afterE].isASCII && code[afterE].isNumber)) {
                                    j = code.index(after: afterE)
                                } else {
                                    break
                                }
                            } else {
                                break
                            }
                        }
                        // Optional numeric suffix (e.g. `1.0f`, `32u32`, `0usize`)
                        while j < end && isIdentContinue(code[j]) {
                            j = code.index(after: j)
                        }
                    }
                    emit(i..<j, color: numberColor)
                    i = j
                    continue
                }
            }

            // Identifiers, keywords, types, literals, Rust macros
            if isIdentStart(ch) {
                var j = code.index(after: i)
                while j < end && isIdentContinue(code[j]) {
                    j = code.index(after: j)
                }
                let word = String(code[i..<j])
                if language == .rust && j < end && code[j] == "!" {
                    let afterBang = code.index(after: j)
                    emit(i..<afterBang, color: typeColor)
                    i = afterBang
                    continue
                } else if kwSet.contains(word) {
                    emit(i..<j, color: keywordColor)
                } else if literalSet.contains(word) {
                    emit(i..<j, color: numberColor)
                } else if builtinSet.contains(word) || isPascalCaseType(word) {
                    emit(i..<j, color: typeColor)
                }
                i = j
                continue
            }

            i = code.index(after: i)
        }

        flushPlain(upTo: end)
        return result
    }

    private static func matchCharLiteral(in code: String, from start: String.Index) -> String.Index? {
        let end = code.endIndex
        var j = code.index(after: start)
        guard j < end, code[j] != "'", code[j] != "\n" else { return nil }
        if code[j] == "\\" {
            j = code.index(after: j)
            guard j < end, code[j] != "\n" else { return nil }
            j = code.index(after: j)
        } else {
            j = code.index(after: j)
        }
        guard j < end, code[j] == "'" else { return nil }
        return code.index(after: j)
    }

    private static func isIdentStart(_ ch: Character) -> Bool {
        ch == "_" || (ch.isASCII && ch.isLetter)
    }

    private static func isIdentContinue(_ ch: Character) -> Bool {
        ch == "_" || (ch.isASCII && (ch.isLetter || ch.isNumber))
    }

    private static func isPascalCaseType(_ word: String) -> Bool {
        guard let first = word.first, first.isUppercase, word.count >= 2 else { return false }
        return word.contains(where: \.isLowercase)
    }

    private static func keywords(for language: Language) -> Set<String> {
        switch language {
        case .rust:
            return [
                "as", "async", "await", "break", "const", "continue", "crate", "dyn",
                "else", "enum", "extern", "fn", "for", "if", "impl", "in", "let",
                "loop", "match", "mod", "move", "mut", "pub", "ref", "return",
                "static", "struct", "super", "trait", "type", "unsafe", "use",
                "where", "while",
            ]
        case .swift:
            return [
                "actor", "as", "async", "await", "break", "case", "catch", "class",
                "continue", "default", "defer", "do", "else", "enum", "extension",
                "fallthrough", "fileprivate", "for", "func", "guard", "if", "import",
                "in", "init", "inout", "internal", "is", "let", "mutating", "nonisolated",
                "open", "operator", "override", "private", "protocol", "public", "repeat",
                "rethrows", "return", "some", "static", "struct", "subscript", "switch",
                "throw", "throws", "try", "typealias", "var", "weak", "where", "while",
            ]
        case .python:
            return [
                "and", "as", "assert", "async", "await", "break", "class", "continue",
                "def", "del", "elif", "else", "except", "finally", "for", "from",
                "global", "if", "import", "in", "is", "lambda", "match", "nonlocal",
                "not", "or", "pass", "raise", "return", "try", "while", "with", "yield",
            ]
        case .javascript:
            return [
                "as", "async", "await", "break", "case", "catch", "class", "const",
                "continue", "debugger", "default", "delete", "do", "else", "enum",
                "export", "extends", "finally", "for", "from", "function", "if",
                "implements", "import", "in", "instanceof", "interface", "let", "new",
                "of", "private", "protected", "public", "readonly", "return", "static",
                "super", "switch", "this", "throw", "try", "type", "typeof", "var",
                "void", "while", "yield",
            ]
        case .cLike:
            return [
                "auto", "break", "case", "class", "const", "constexpr", "constant",
                "continue", "default", "device", "do", "else", "enum", "extern", "for",
                "goto", "if", "inline", "kernel", "namespace", "nullptr", "private",
                "protected", "public", "register", "return", "sizeof", "static", "struct",
                "switch", "template", "thread", "threadgroup", "typedef", "typename",
                "union", "unsigned", "using", "vertex", "fragment", "virtual", "volatile",
                "while",
            ]
        case .shell:
            return [
                "case", "do", "done", "elif", "else", "esac", "export", "fi", "for",
                "function", "if", "in", "local", "return", "set", "then", "until", "while",
            ]
        case .json, .plain:
            return []
        }
    }

    private static func builtinTypes(for language: Language) -> Set<String> {
        switch language {
        case .rust:
            return [
                "bool", "char", "str", "usize", "isize",
                "u8", "u16", "u32", "u64", "u128",
                "i8", "i16", "i32", "i64", "i128",
                "f16", "f32", "f64", "Self",
            ]
        case .swift:
            return ["Self", "Any", "AnyObject", "Void"]
        case .python:
            return ["int", "float", "str", "bool", "list", "dict", "set", "tuple", "bytes", "object"]
        case .javascript:
            return ["number", "string", "boolean", "unknown", "never", "any", "object", "symbol", "bigint"]
        case .cLike:
            return [
                "void", "bool", "char", "short", "int", "long", "float", "double", "half",
                "uint", "ushort", "uchar", "size_t", "int8_t", "int16_t", "int32_t", "int64_t",
                "uint8_t", "uint16_t", "uint32_t", "uint64_t",
                "float2", "float3", "float4", "half2", "half3", "half4",
                "uint2", "uint3", "uint4", "int2", "int3", "int4", "bfloat",
            ]
        case .json, .shell, .plain:
            return []
        }
    }

    private static func literals(for language: Language) -> Set<String> {
        switch language {
        case .rust:
            return ["true", "false", "self"]
        case .swift:
            return ["true", "false", "nil", "self"]
        case .python:
            return ["True", "False", "None", "self"]
        case .javascript:
            return ["true", "false", "null", "undefined", "NaN", "Infinity"]
        case .cLike:
            return ["true", "false", "NULL", "nil", "YES", "NO"]
        case .json:
            return ["true", "false", "null"]
        case .shell:
            return ["true", "false"]
        case .plain:
            return []
        }
    }
}
