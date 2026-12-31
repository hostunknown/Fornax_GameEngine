//! Lexer for FornaxScript (`.fx`).

use core::fmt;

/// Source location for diagnostic messages.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct Span {
    pub line: usize,
    pub column: usize,
}

/// Token variants produced by [`Lexer`].
#[derive(Clone, Debug, PartialEq)]
pub enum TokenKind {
    // Literals
    Number(f64),
    String(String),
    Ident(String),

    // Keywords
    Let,
    Fn,
    If,
    Else,
    While,
    Return,
    True,
    False,
    Null,

    // Arithmetic & unary operators
    Plus,
    Minus,
    Star,
    Slash,
    Percent,
    Bang,

    // Assignment operators
    Assign,
    PlusAssign,
    MinusAssign,
    StarAssign,
    SlashAssign,

    // Comparison & logical operators
    EqEq,
    BangEq,
    Lt,
    LtEq,
    Gt,
    GtEq,
    AndAnd,
    OrOr,

    // Punctuation
    LParen,
    RParen,
    LBrace,
    RBrace,
    Comma,
    Semicolon,

    Eof,
}

/// A single lexed token with its source span.
#[derive(Clone, Debug, PartialEq)]
pub struct Token {
    pub kind: TokenKind,
    pub span: Span,
}

/// Error emitted during lexing, parsing, compilation, or VM execution.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ScriptError {
    Lex { line: usize, column: usize, message: String },
    Parse { line: usize, column: usize, message: String },
    Compile { line: usize, message: String },
    Runtime(String),
    InstructionLimitExceeded(usize),
    StackOverflow,
}

impl fmt::Display for ScriptError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Lex { line, column, message } => {
                write!(f, "lex error at {line}:{column}: {message}")
            }
            Self::Parse { line, column, message } => {
                write!(f, "parse error at {line}:{column}: {message}")
            }
            Self::Compile { line, message } => {
                write!(f, "compile error at line {line}: {message}")
            }
            Self::Runtime(msg) => write!(f, "runtime error: {msg}"),
            Self::InstructionLimitExceeded(limit) => {
                write!(f, "script exceeded sandbox limit of {limit} instructions")
            }
            Self::StackOverflow => write!(f, "script call stack overflow"),
        }
    }
}

impl std::error::Error for ScriptError {}

/// Stateful scanner turning `.fx` source text into [`Token`]s.
pub struct Lexer<'a> {
    bytes: &'a [u8],
    source: &'a str,
    pos: usize,
    line: usize,
    column: usize,
}

impl<'a> Lexer<'a> {
    pub fn new(source: &'a str) -> Self {
        Self {
            bytes: source.as_bytes(),
            source,
            pos: 0,
            line: 1,
            column: 1,
        }
    }

    /// Tokenizes the entire source string into a `Vec<Token>` ending with [`TokenKind::Eof`].
    pub fn tokenize(mut self) -> Result<Vec<Token>, ScriptError> {
        let mut tokens = Vec::new();
        loop {
            let tok = self.next_token()?;
            let is_eof = tok.kind == TokenKind::Eof;
            tokens.push(tok);
            if is_eof {
                break;
            }
        }
        Ok(tokens)
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn peek_next(&self) -> Option<u8> {
        self.bytes.get(self.pos + 1).copied()
    }

    fn advance(&mut self) -> Option<u8> {
        let b = self.peek()?;
        self.pos += 1;
        if b == b'\n' {
            self.line += 1;
            self.column = 1;
        } else {
            self.column += 1;
        }
        Some(b)
    }

    fn match_byte(&mut self, expected: u8) -> bool {
        if self.peek() == Some(expected) {
            self.advance();
            true
        } else {
            false
        }
    }

    fn skip_whitespace_and_comments(&mut self) -> Result<(), ScriptError> {
        loop {
            match self.peek() {
                Some(b' ' | b'\t' | b'\r' | b'\n') => {
                    self.advance();
                }
                Some(b'/') if self.peek_next() == Some(b'/') => {
                    while let Some(b) = self.peek() {
                        if b == b'\n' {
                            break;
                        }
                        self.advance();
                    }
                }
                Some(b'/') if self.peek_next() == Some(b'*') => {
                    let start_line = self.line;
                    let start_col = self.column;
                    self.advance();
                    self.advance();
                    let mut closed = false;
                    while let Some(b) = self.advance() {
                        if b == b'*' && self.peek() == Some(b'/') {
                            self.advance();
                            closed = true;
                            break;
                        }
                    }
                    if !closed {
                        return Err(ScriptError::Lex {
                            line: start_line,
                            column: start_col,
                            message: "unterminated block comment".into(),
                        });
                    }
                }
                _ => return Ok(()),
            }
        }
    }

    fn next_token(&mut self) -> Result<Token, ScriptError> {
        self.skip_whitespace_and_comments()?;
        let span = Span { line: self.line, column: self.column };

        let Some(b) = self.peek() else {
            return Ok(Token { kind: TokenKind::Eof, span });
        };

        if b.is_ascii_digit() {
            return self.lex_number(span);
        }
        if b.is_ascii_alphabetic() || b == b'_' {
            return Ok(self.lex_ident_or_keyword(span));
        }
        if b == b'"' {
            return self.lex_string(span);
        }

        self.advance();
        let kind = match b {
            b'(' => TokenKind::LParen,
            b')' => TokenKind::RParen,
            b'{' => TokenKind::LBrace,
            b'}' => TokenKind::RBrace,
            b',' => TokenKind::Comma,
            b';' => TokenKind::Semicolon,
            b'%' => TokenKind::Percent,
            b'+' => {
                if self.match_byte(b'=') {
                    TokenKind::PlusAssign
                } else {
                    TokenKind::Plus
                }
            }
            b'-' => {
                if self.match_byte(b'=') {
                    TokenKind::MinusAssign
                } else {
                    TokenKind::Minus
                }
            }
            b'*' => {
                if self.match_byte(b'=') {
                    TokenKind::StarAssign
                } else {
                    TokenKind::Star
                }
            }
            b'/' => {
                if self.match_byte(b'=') {
                    TokenKind::SlashAssign
                } else {
                    TokenKind::Slash
                }
            }
            b'=' => {
                if self.match_byte(b'=') {
                    TokenKind::EqEq
                } else {
                    TokenKind::Assign
                }
            }
            b'!' => {
                if self.match_byte(b'=') {
                    TokenKind::BangEq
                } else {
                    TokenKind::Bang
                }
            }
            b'<' => {
                if self.match_byte(b'=') {
                    TokenKind::LtEq
                } else {
                    TokenKind::Lt
                }
            }
            b'>' => {
                if self.match_byte(b'=') {
                    TokenKind::GtEq
                } else {
                    TokenKind::Gt
                }
            }
            b'&' => {
                if self.match_byte(b'&') {
                    TokenKind::AndAnd
                } else {
                    return Err(ScriptError::Lex {
                        line: span.line,
                        column: span.column,
                        message: "expected '&&' after '&'".into(),
                    });
                }
            }
            b'|' => {
                if self.match_byte(b'|') {
                    TokenKind::OrOr
                } else {
                    return Err(ScriptError::Lex {
                        line: span.line,
                        column: span.column,
                        message: "expected '||' after '|'".into(),
                    });
                }
            }
            other => {
                return Err(ScriptError::Lex {
                    line: span.line,
                    column: span.column,
                    message: format!("unexpected character '{}'", other as char),
                });
            }
        };

        Ok(Token { kind, span })
    }

    fn lex_number(&mut self, span: Span) -> Result<Token, ScriptError> {
        let start = self.pos;
        while self.peek().is_some_and(|c| c.is_ascii_digit()) {
            self.advance();
        }
        if self.peek() == Some(b'.') && self.peek_next().is_some_and(|c| c.is_ascii_digit()) {
            self.advance();
            while self.peek().is_some_and(|c| c.is_ascii_digit()) {
                self.advance();
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            let save_pos = self.pos;
            let save_line = self.line;
            let save_col = self.column;
            self.advance();
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.advance();
            }
            if self.peek().is_some_and(|c| c.is_ascii_digit()) {
                while self.peek().is_some_and(|c| c.is_ascii_digit()) {
                    self.advance();
                }
            } else {
                self.pos = save_pos;
                self.line = save_line;
                self.column = save_col;
            }
        }

        let slice = &self.source[start..self.pos];
        let val = slice.parse::<f64>().map_err(|_| ScriptError::Lex {
            line: span.line,
            column: span.column,
            message: format!("invalid number literal '{slice}'"),
        })?;
        Ok(Token { kind: TokenKind::Number(val), span })
    }

    fn lex_ident_or_keyword(&mut self, span: Span) -> Token {
        let start = self.pos;
        while self.peek().is_some_and(|c| c.is_ascii_alphanumeric() || c == b'_') {
            self.advance();
        }
        let text = &self.source[start..self.pos];
        let kind = match text {
            "let" => TokenKind::Let,
            "fn" => TokenKind::Fn,
            "if" => TokenKind::If,
            "else" => TokenKind::Else,
            "while" => TokenKind::While,
            "return" => TokenKind::Return,
            "true" => TokenKind::True,
            "false" => TokenKind::False,
            "null" => TokenKind::Null,
            _ => TokenKind::Ident(text.to_string()),
        };
        Token { kind, span }
    }

    fn lex_string(&mut self, span: Span) -> Result<Token, ScriptError> {
        self.advance(); // consume opening quote
        let mut out = String::new();
        loop {
            let Some(b) = self.advance() else {
                return Err(ScriptError::Lex {
                    line: span.line,
                    column: span.column,
                    message: "unterminated string literal".into(),
                });
            };
            match b {
                b'"' => return Ok(Token { kind: TokenKind::String(out), span }),
                b'\\' => {
                    let Some(esc) = self.advance() else {
                        return Err(ScriptError::Lex {
                            line: span.line,
                            column: span.column,
                            message: "unterminated escape sequence".into(),
                        });
                    };
                    match esc {
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'\\' => out.push('\\'),
                        b'"' => out.push('"'),
                        other => out.push(other as char),
                    }
                }
                other => out.push(other as char),
            }
        }
    }
}
