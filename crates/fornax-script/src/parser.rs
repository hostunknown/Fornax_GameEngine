//! Recursive-descent AST parser for FornaxScript (`.fx`).

use crate::lexer::{ScriptError, Span, Token, TokenKind};

/// Complete parsed FornaxScript program.
#[derive(Clone, Debug, PartialEq)]
pub struct Program {
    pub statements: Vec<Stmt>,
}

/// Statement AST node.
#[derive(Clone, Debug, PartialEq)]
pub enum Stmt {
    Let {
        name: String,
        init: Expr,
        line: usize,
    },
    FnDecl {
        name: String,
        params: Vec<String>,
        body: Vec<Stmt>,
        line: usize,
    },
    If {
        cond: Expr,
        then_branch: Vec<Stmt>,
        else_branch: Option<Vec<Stmt>>,
        line: usize,
    },
    While {
        cond: Expr,
        body: Vec<Stmt>,
        line: usize,
    },
    Return {
        value: Option<Expr>,
        line: usize,
    },
    Block {
        statements: Vec<Stmt>,
        line: usize,
    },
    Expr {
        expr: Expr,
        line: usize,
    },
}

/// Literal constant value in the AST.
#[derive(Clone, Debug, PartialEq)]
pub enum Literal {
    Float(f64),
    Bool(bool),
    Str(String),
    Null,
}

/// Unary operator.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum UnaryOp {
    Neg,
    Not,
}

/// Binary operator.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum BinaryOp {
    Add,
    Sub,
    Mul,
    Div,
    Mod,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    And,
    Or,
}

/// Expression AST node.
#[derive(Clone, Debug, PartialEq)]
pub enum Expr {
    Literal {
        value: Literal,
        line: usize,
    },
    Ident {
        name: String,
        line: usize,
    },
    Assign {
        name: String,
        value: Box<Expr>,
        line: usize,
    },
    Unary {
        op: UnaryOp,
        operand: Box<Expr>,
        line: usize,
    },
    Binary {
        op: BinaryOp,
        left: Box<Expr>,
        right: Box<Expr>,
        line: usize,
    },
    Call {
        callee: String,
        args: Vec<Expr>,
        line: usize,
    },
}

impl Expr {
    pub fn line(&self) -> usize {
        match self {
            Self::Literal { line, .. }
            | Self::Ident { line, .. }
            | Self::Assign { line, .. }
            | Self::Unary { line, .. }
            | Self::Binary { line, .. }
            | Self::Call { line, .. } => *line,
        }
    }
}

/// Recursive-descent parser turning a token stream into a [`Program`] AST.
pub struct Parser {
    tokens: Vec<Token>,
    pos: usize,
}

impl Parser {
    pub fn new(tokens: Vec<Token>) -> Self {
        Self { tokens, pos: 0 }
    }

    pub fn parse_program(mut self) -> Result<Program, ScriptError> {
        let mut statements = Vec::new();
        while !self.is_eof() {
            statements.push(self.parse_stmt()?);
        }
        Ok(Program { statements })
    }

    fn current(&self) -> &Token {
        self.tokens
            .get(self.pos)
            .unwrap_or_else(|| self.tokens.last().expect("token stream always ends in Eof"))
    }

    fn is_eof(&self) -> bool {
        self.current().kind == TokenKind::Eof
    }

    fn span(&self) -> Span {
        self.current().span
    }

    fn advance(&mut self) -> Token {
        let tok = self.current().clone();
        if self.pos + 1 < self.tokens.len() {
            self.pos += 1;
        }
        tok
    }

    fn check(&self, kind: &TokenKind) -> bool {
        &self.current().kind == kind
    }

    fn match_kind(&mut self, kind: &TokenKind) -> bool {
        if self.check(kind) {
            self.advance();
            true
        } else {
            false
        }
    }

    fn expect(&mut self, expected: &TokenKind, description: &str) -> Result<Token, ScriptError> {
        if self.check(expected) {
            Ok(self.advance())
        } else {
            let sp = self.span();
            Err(ScriptError::Parse {
                line: sp.line,
                column: sp.column,
                message: format!("expected {description}, found {:?}", self.current().kind),
            })
        }
    }

    fn expect_ident(&mut self, description: &str) -> Result<(String, Span), ScriptError> {
        let tok = self.current().clone();
        if let TokenKind::Ident(name) = tok.kind {
            self.advance();
            Ok((name, tok.span))
        } else {
            Err(ScriptError::Parse {
                line: tok.span.line,
                column: tok.span.column,
                message: format!("expected {description}, found {:?}", tok.kind),
            })
        }
    }

    fn consume_stmt_terminator(&mut self) -> Result<(), ScriptError> {
        if self.match_kind(&TokenKind::Semicolon)
            || self.check(&TokenKind::RBrace)
            || self.is_eof()
        {
            Ok(())
        } else {
            let sp = self.span();
            Err(ScriptError::Parse {
                line: sp.line,
                column: sp.column,
                message: format!("expected ';' after statement, found {:?}", self.current().kind),
            })
        }
    }

    fn parse_stmt(&mut self) -> Result<Stmt, ScriptError> {
        match self.current().kind {
            TokenKind::Let => self.parse_let_stmt(),
            TokenKind::Fn => self.parse_fn_decl(),
            TokenKind::If => self.parse_if_stmt(),
            TokenKind::While => self.parse_while_stmt(),
            TokenKind::Return => self.parse_return_stmt(),
            TokenKind::LBrace => {
                let line = self.span().line;
                let statements = self.parse_block()?;
                Ok(Stmt::Block { statements, line })
            }
            _ => {
                let line = self.span().line;
                let expr = self.parse_expr()?;
                self.consume_stmt_terminator()?;
                Ok(Stmt::Expr { expr, line })
            }
        }
    }

    fn parse_let_stmt(&mut self) -> Result<Stmt, ScriptError> {
        let line = self.advance().span.line;
        let (name, _) = self.expect_ident("variable name")?;
        let init = if self.match_kind(&TokenKind::Assign) {
            self.parse_expr()?
        } else {
            Expr::Literal { value: Literal::Null, line }
        };
        self.consume_stmt_terminator()?;
        Ok(Stmt::Let { name, init, line })
    }

    fn parse_fn_decl(&mut self) -> Result<Stmt, ScriptError> {
        let line = self.advance().span.line;
        let (name, _) = self.expect_ident("function name")?;
        self.expect(&TokenKind::LParen, "'('")?;
        let mut params = Vec::new();
        if !self.check(&TokenKind::RParen) {
            loop {
                let (param, _) = self.expect_ident("parameter name")?;
                params.push(param);
                if !self.match_kind(&TokenKind::Comma) {
                    break;
                }
            }
        }
        self.expect(&TokenKind::RParen, "')'")?;
        let body = self.parse_block()?;
        Ok(Stmt::FnDecl { name, params, body, line })
    }

    fn parse_if_stmt(&mut self) -> Result<Stmt, ScriptError> {
        let line = self.advance().span.line;
        let cond = self.parse_expr()?;
        let then_branch = self.parse_block()?;
        let else_branch = if self.match_kind(&TokenKind::Else) {
            if self.check(&TokenKind::If) {
                Some(vec![self.parse_if_stmt()?])
            } else {
                Some(self.parse_block()?)
            }
        } else {
            None
        };
        Ok(Stmt::If { cond, then_branch, else_branch, line })
    }

    fn parse_while_stmt(&mut self) -> Result<Stmt, ScriptError> {
        let line = self.advance().span.line;
        let cond = self.parse_expr()?;
        let body = self.parse_block()?;
        Ok(Stmt::While { cond, body, line })
    }

    fn parse_return_stmt(&mut self) -> Result<Stmt, ScriptError> {
        let line = self.advance().span.line;
        let value = if self.check(&TokenKind::Semicolon)
            || self.check(&TokenKind::RBrace)
            || self.is_eof()
        {
            None
        } else {
            Some(self.parse_expr()?)
        };
        self.consume_stmt_terminator()?;
        Ok(Stmt::Return { value, line })
    }

    fn parse_block(&mut self) -> Result<Vec<Stmt>, ScriptError> {
        self.expect(&TokenKind::LBrace, "'{'")?;
        let mut stmts = Vec::new();
        while !self.check(&TokenKind::RBrace) && !self.is_eof() {
            stmts.push(self.parse_stmt()?);
        }
        self.expect(&TokenKind::RBrace, "'}'")?;
        Ok(stmts)
    }

    fn parse_expr(&mut self) -> Result<Expr, ScriptError> {
        self.parse_assignment()
    }

    fn parse_assignment(&mut self) -> Result<Expr, ScriptError> {
        let lhs = self.parse_or()?;
        let compound_op = match self.current().kind {
            TokenKind::Assign => Some(None),
            TokenKind::PlusAssign => Some(Some(BinaryOp::Add)),
            TokenKind::MinusAssign => Some(Some(BinaryOp::Sub)),
            TokenKind::StarAssign => Some(Some(BinaryOp::Mul)),
            TokenKind::SlashAssign => Some(Some(BinaryOp::Div)),
            _ => None,
        };
        if let Some(op_opt) = compound_op {
            let line = self.advance().span.line;
            let rhs = self.parse_assignment()?;
            let Expr::Ident { name, .. } = lhs else {
                return Err(ScriptError::Parse {
                    line,
                    column: 1,
                    message: "left-hand side of assignment must be a variable identifier".into(),
                });
            };
            let value = match op_opt {
                None => rhs,
                Some(bin_op) => Expr::Binary {
                    op: bin_op,
                    left: Box::new(Expr::Ident { name: name.clone(), line }),
                    right: Box::new(rhs),
                    line,
                },
            };
            return Ok(Expr::Assign { name, value: Box::new(value), line });
        }
        Ok(lhs)
    }

    fn parse_or(&mut self) -> Result<Expr, ScriptError> {
        let mut expr = self.parse_and()?;
        while self.match_kind(&TokenKind::OrOr) {
            let line = expr.line();
            let right = self.parse_and()?;
            expr = Expr::Binary {
                op: BinaryOp::Or,
                left: Box::new(expr),
                right: Box::new(right),
                line,
            };
        }
        Ok(expr)
    }

    fn parse_and(&mut self) -> Result<Expr, ScriptError> {
        let mut expr = self.parse_equality()?;
        while self.match_kind(&TokenKind::AndAnd) {
            let line = expr.line();
            let right = self.parse_equality()?;
            expr = Expr::Binary {
                op: BinaryOp::And,
                left: Box::new(expr),
                right: Box::new(right),
                line,
            };
        }
        Ok(expr)
    }

    fn parse_equality(&mut self) -> Result<Expr, ScriptError> {
        let mut expr = self.parse_comparison()?;
        loop {
            let op = match self.current().kind {
                TokenKind::EqEq => BinaryOp::Eq,
                TokenKind::BangEq => BinaryOp::Ne,
                _ => break,
            };
            let line = self.advance().span.line;
            let right = self.parse_comparison()?;
            expr = Expr::Binary { op, left: Box::new(expr), right: Box::new(right), line };
        }
        Ok(expr)
    }

    fn parse_comparison(&mut self) -> Result<Expr, ScriptError> {
        let mut expr = self.parse_term()?;
        loop {
            let op = match self.current().kind {
                TokenKind::Lt => BinaryOp::Lt,
                TokenKind::LtEq => BinaryOp::Le,
                TokenKind::Gt => BinaryOp::Gt,
                TokenKind::GtEq => BinaryOp::Ge,
                _ => break,
            };
            let line = self.advance().span.line;
            let right = self.parse_term()?;
            expr = Expr::Binary { op, left: Box::new(expr), right: Box::new(right), line };
        }
        Ok(expr)
    }

    fn parse_term(&mut self) -> Result<Expr, ScriptError> {
        let mut expr = self.parse_factor()?;
        loop {
            let op = match self.current().kind {
                TokenKind::Plus => BinaryOp::Add,
                TokenKind::Minus => BinaryOp::Sub,
                _ => break,
            };
            let line = self.advance().span.line;
            let right = self.parse_factor()?;
            expr = Expr::Binary { op, left: Box::new(expr), right: Box::new(right), line };
        }
        Ok(expr)
    }

    fn parse_factor(&mut self) -> Result<Expr, ScriptError> {
        let mut expr = self.parse_unary()?;
        loop {
            let op = match self.current().kind {
                TokenKind::Star => BinaryOp::Mul,
                TokenKind::Slash => BinaryOp::Div,
                TokenKind::Percent => BinaryOp::Mod,
                _ => break,
            };
            let line = self.advance().span.line;
            let right = self.parse_unary()?;
            expr = Expr::Binary { op, left: Box::new(expr), right: Box::new(right), line };
        }
        Ok(expr)
    }

    fn parse_unary(&mut self) -> Result<Expr, ScriptError> {
        match self.current().kind {
            TokenKind::Minus => {
                let line = self.advance().span.line;
                let operand = self.parse_unary()?;
                Ok(Expr::Unary { op: UnaryOp::Neg, operand: Box::new(operand), line })
            }
            TokenKind::Bang => {
                let line = self.advance().span.line;
                let operand = self.parse_unary()?;
                Ok(Expr::Unary { op: UnaryOp::Not, operand: Box::new(operand), line })
            }
            _ => self.parse_primary(),
        }
    }

    fn parse_primary(&mut self) -> Result<Expr, ScriptError> {
        let tok = self.advance();
        let line = tok.span.line;
        match tok.kind {
            TokenKind::Number(n) => Ok(Expr::Literal { value: Literal::Float(n), line }),
            TokenKind::True => Ok(Expr::Literal { value: Literal::Bool(true), line }),
            TokenKind::False => Ok(Expr::Literal { value: Literal::Bool(false), line }),
            TokenKind::Null => Ok(Expr::Literal { value: Literal::Null, line }),
            TokenKind::String(s) => Ok(Expr::Literal { value: Literal::Str(s), line }),
            TokenKind::Ident(name) => {
                if self.match_kind(&TokenKind::LParen) {
                    let mut args = Vec::new();
                    if !self.check(&TokenKind::RParen) {
                        loop {
                            args.push(self.parse_expr()?);
                            if !self.match_kind(&TokenKind::Comma) {
                                break;
                            }
                        }
                    }
                    self.expect(&TokenKind::RParen, "')'")?;
                    Ok(Expr::Call { callee: name, args, line })
                } else {
                    Ok(Expr::Ident { name, line })
                }
            }
            TokenKind::LParen => {
                let expr = self.parse_expr()?;
                self.expect(&TokenKind::RParen, "')'")?;
                Ok(expr)
            }
            other => Err(ScriptError::Parse {
                line: tok.span.line,
                column: tok.span.column,
                message: format!("unexpected token {other:?} in expression"),
            }),
        }
    }
}
